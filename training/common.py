# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""What all training stages share: settings, sharding, adapters, averages and files."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from pixrenderer.models.encoders import AppearanceEncoder, StructureEncoder
from pixrenderer.models.transformer import RendererTransformer

from .model import Renderer, use_interval_head, use_linear_head

# Settings


def settings(description: str) -> SimpleNamespace:
    """A YAML file, with `key=value` arguments on top."""
    import yaml

    # YAML takes 5e-5 for text, as it has no decimal point.
    number = re.compile(r"[-+]?\d+(\.\d*)?[eE][-+]?\d+$")
    yaml.SafeLoader.add_implicit_resolver("tag:yaml.org,2002:float", number, list("+-0123456789"))
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*", metavar="key=value")
    args = parser.parse_args()
    values = yaml.safe_load(Path(args.config).read_text())
    for item in args.overrides:
        key, value = item.split("=", 1)
        if key not in values:
            raise SystemExit(f"unknown setting {key!r}, the config has: {', '.join(values)}")
        values[key] = yaml.safe_load(value)
    return SimpleNamespace(**values)


def start(config: SimpleNamespace) -> SimpleNamespace:
    """Join the process group and seed this rank."""
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(config.seed + rank)
    if rank == 0:
        Path(config.out).mkdir(parents=True, exist_ok=True)
        (Path(config.out) / "config.json").write_text(json.dumps(vars(config), indent=2))
    dist.barrier()
    mesh = init_device_mesh("cuda", (world,))
    return SimpleNamespace(
        rank=rank, world=world, device=torch.device("cuda", local), mesh=mesh, clock=time.monotonic(),
        random=random.Random(config.seed + 7919 * rank),  # different on every rank
        shared=random.Random(config.seed),  # the same on every rank
    )


# Models


def load_transformer(folder: str | Path, head: str) -> RendererTransformer:
    """The transformer of a checkpoint folder, or the original one from a download of Wan2.2-TI2V-5B.

    `head` is "linear" for the multi-step models of stages 1 and 2 and "interval" for the few-step ones. An interval
    head is made from a linear one when the checkpoint has none.
    """
    folder = Path(folder)
    names = ("transformer-*.safetensors", "diffusion_pytorch_model-*.safetensors")
    files = [file for name in names for file in sorted(folder.glob(name))]
    if not files:
        raise FileNotFoundError(f"no transformer in {folder}")
    state = {}
    for file in files:
        state.update(load_file(file))
    with torch.device("meta"):
        model = RendererTransformer()
        if "head.head.weight" in state:
            use_linear_head(model)
    new = {"role_embedding.weight", "no_reference", "no_structure"} - set(state)  # not in Wan2.2, they start at zero
    dtype = next(iter(state.values())).dtype
    shapes = {name: p.shape for name, p in model.named_parameters()}
    state.update({name: torch.zeros(shapes[name], dtype=dtype) for name in new})
    model.load_state_dict(state, strict=True, assign=True)
    if head == "interval" and "head.head.weight" in state:
        use_interval_head(model)
    if head == "linear" and "head.head.weight" not in state:
        raise ValueError(f"{folder} holds a few-step model")
    return model


def load_encoder(file: str | Path, kind: type = StructureEncoder) -> StructureEncoder | AppearanceEncoder:
    with torch.device("meta"):
        model = kind()
    model.load_state_dict(load_file(file), strict=True, assign=True)
    return model


def frozen(module: nn.Module, device: torch.device) -> nn.Module:
    return module.to(device, torch.bfloat16).eval().requires_grad_(False)


def shard(model: Renderer, context: SimpleNamespace) -> Renderer:
    """Spread the parameters over all GPUs, one transformer block at a time. Blocks run in bfloat16."""
    policy = MixedPrecisionPolicy(torch.bfloat16, torch.float32, cast_forward_inputs=False)
    for block in model.transformer.blocks:
        fully_shard(block, mesh=context.mesh, mp_policy=policy)
    fully_shard(model, mesh=context.mesh, mp_policy=policy)
    return model


# Low-rank adapters


class Adapted(nn.Module):
    """A frozen linear layer plus a trainable low-rank matrix. `weight` is their sum."""

    def __init__(self, base: nn.Linear, rank: int, generator: torch.Generator):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5), generator=generator)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + (self.up @ self.down).to(self.base.weight.dtype)

    @property
    def bias(self) -> torch.Tensor:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))


ADAPTED = ("self_attn", "cross_attn", "ffn", "basis_proj")


def add_adapters(model: Renderer, rank: int, seed: int) -> None:
    """Freeze the model and adapt every attention and feed-forward layer, and the interval head if there is one."""
    model.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    for name, module in list(model.transformer.named_modules()):
        for child, layer in list(module.named_children()):
            if isinstance(layer, nn.Linear) and any(k in f"{name}.{child}" for k in ADAPTED):
                setattr(module, child, Adapted(layer, rank, generator))


def load_adapters(model: Renderer, folder: str | Path) -> None:
    """Continue with the adapters that a checkpoint folder keeps next to its merged weights."""
    state = load_file(Path(folder) / "adapters.safetensors")
    own = {name for name, p in model.transformer.named_parameters() if p.requires_grad}
    if own != set(state):
        raise ValueError(f"the adapters in {folder} do not fit this model")
    model.transformer.load_state_dict(state, strict=False)


def trainable(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


# Averages of the weights


class Average:
    """A running average of the trainable parameters. Every rank averages the shards it holds.

    "warm" lets the average grow longer until it reaches `decay`. "power" is the power-function average of EDM2, where
    `decay` is its relative width.
    """

    def __init__(self, model: nn.Module, decay: float, kind: str = "fixed"):
        self.parameters = [p.detach().to_local() if isinstance(p, DTensor) else p.detach() for p in trainable(model)]
        self.values = [p.clone() for p in self.parameters]
        self.decay, self.kind = decay, kind
        if kind == "power":  # the exponent with the wanted relative width
            import numpy as np

            roots = np.roots([1, 7, 16 - decay**-2, 12 - decay**-2])
            self.exponent = float(roots[np.isclose(roots.imag, 0)].real.max())

    def rate(self, step: int) -> float:
        """How much of the average is kept at a step, counted from 1."""
        if self.kind == "warm":
            return min(self.decay, (1 + step) / (10 + step))
        if self.kind == "power":
            return (1 - 1 / step) ** (self.exponent + 1)
        return self.decay

    @torch.no_grad()
    def update(self, step: int) -> None:
        torch._foreach_lerp_(self.values, self.parameters, 1 - self.rate(step))

    @contextmanager
    def applied(self):
        """The model with the averaged weights, to save them."""
        online = [p.clone() for p in self.parameters]
        torch._foreach_copy_(self.parameters, self.values)
        yield
        torch._foreach_copy_(self.parameters, online)


# Steps and files


def learning_rate(step: int, warmup: int, decay_from: int | None = None, decay_steps: int = 1) -> float:
    """The factor of a step, counted from 0: a linear warm-up, a constant part, and a cosine down to 15%."""
    if step < warmup:
        return (step + 1) / warmup
    if decay_from is None or step < decay_from:
        return 1.0
    return 0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - decay_from) / decay_steps)))


def update(model: nn.Module, optimizer: torch.optim.Optimizer, max_norm: float) -> float:
    """Clip the gradients, take a step and clear them. A step with a gradient that is not finite is an error."""
    norm = torch.nn.utils.clip_grad_norm_(trainable(model), max_norm, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)


def average(value: torch.Tensor | float, context: SimpleNamespace) -> float:
    value = torch.as_tensor(value, dtype=torch.float32, device=context.device).detach().clone()
    dist.all_reduce(value)
    return float(value) / context.world


def report(context: SimpleNamespace, config: SimpleNamespace, step: int, **values: float) -> None:
    """Print and log values that are the mean over ranks, with the peak memory of this GPU in GB."""
    values = {k: round(average(v, context), 6) for k, v in values.items()}
    if context.rank == 0:
        seconds, memory = time.monotonic() - context.clock, torch.cuda.max_memory_allocated() / 1e9
        line = json.dumps({"step": step, "seconds": round(seconds, 1), "memory": round(memory, 1), **values})
        print(line, flush=True)
        with (Path(config.out) / "log.jsonl").open("a") as file:
            print(line, file=file)


def merged(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A state without adapters: they are added to the layers they belong to, in float32."""
    out = {}
    for name, value in state.items():
        if name.endswith((".down", ".up")):
            continue
        layer = name.removesuffix(".base.weight")
        if layer != name:
            change = state[f"{layer}.up"].float() @ state[f"{layer}.down"].float()
            out[f"{layer}.weight"] = (value.float() + change).to(value.dtype)
        else:
            out[name.replace(".base.bias", ".bias")] = value
    return out


def save(model: Renderer, folder: str | Path, context: SimpleNamespace, dtype: torch.dtype = torch.bfloat16) -> None:
    """Write a checkpoint folder that inference and the next stage can load, with adapters merged into the weights."""
    state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if context.rank == 0:
        folder, prefix = Path(folder), "transformer."
        write(merged(state), folder, dtype)
        adapters = {k.removeprefix(prefix): v.contiguous() for k, v in state.items() if k.endswith((".down", ".up"))}
        if adapters:
            save_file(adapters, folder / "adapters.safetensors", {"format": "pt"})
        print(f"saved {folder}", flush=True)
    dist.barrier()


def write(state: dict[str, torch.Tensor], folder: Path, dtype: torch.dtype, limit: int = 4_900_000_000) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    parts = {"transformer.": {}, "structure_encoder.": {}, "align.": {}}
    for name, value in state.items():
        for prefix, part in parts.items():
            if name.startswith(prefix):
                part[name.removeprefix(prefix)] = value.to(dtype).contiguous()
    shards, size = [{}], 0
    for name, value in parts["transformer."].items():
        if size + value.nbytes > limit:
            shards.append({})
            size = 0
        shards[-1][name] = value
        size += value.nbytes
    for i, tensors in enumerate(shards):
        save_file(tensors, folder / f"transformer-{i + 1:05d}-of-{len(shards):05d}.safetensors", {"format": "pt"})
    for name in ("structure_encoder", "align"):
        if parts[f"{name}."]:
            save_file(parts[f"{name}."], folder / f"{name}.safetensors", {"format": "pt"})
