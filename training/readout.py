# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The pixel readout: from the hidden states of the last sampling step to frames.

A readout belongs to one transformer. `tools/capture_readout.py` renders short clips with that transformer and keeps
small windows of their hidden states, together with the frames that a 3D VAE decodes from the same clips. This script
trains on those windows, and `init` continues from another readout.

    torchrun --nproc-per-node 8 -m training.readout training/configs/readout.yaml
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel

from pixrenderer.models.readout import PixelReadout

from . import common

SIZE = 160  # pixels of a window that count. The rest is context, or lies too close to a cut that is not in the video


def perceptual_loss() -> torch.nn.Module:
    """LPIPS with VGG features. Its normalization gets a finite gradient at zero, which flat black windows reach."""
    import lpips

    def normalize(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
        square = x.square().sum(dim=1, keepdim=True)
        zero = square == 0
        return x / (square.masked_fill(zero, 1).sqrt().masked_fill(zero, 0) + eps)

    lpips.normalize_tensor = normalize
    model = lpips.LPIPS(net="vgg", pretrained=False, verbose=False)
    weights = Path(lpips.__file__).parent / "weights" / "v0.1" / "vgg.pth"  # in a format that torch.load no longer
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)  # reads by default
    return model.cuda().eval().requires_grad_(False)


class Windows:
    """All windows of this rank, on the GPU. Those at the start of a clip are kept apart, as they decode differently."""

    def __init__(self, folder: str, context, seed: int):
        files = sorted(Path(folder).glob("*.safetensors"))
        random.Random(seed).shuffle(files)
        self.start, self.inside = [], []
        for file in files[context.rank :: context.world]:
            window = {k: v.cuda(non_blocking=True) for k, v in load_file(file).items()}
            (self.start if window.pop("start") else self.inside).append(window)
        if not self.start or not self.inside:
            raise ValueError(f"rank {context.rank} needs windows from the start and from the inside of clips")

    def batch(self, step: int, size: int) -> tuple[bool, list[torch.Tensor]]:
        """Every fifth step looks at the start of clips."""
        start = step % 5 == 1
        pool = self.start if start else self.inside
        done = (step - 1) // 5 if start else (step - 1) - (step + 3) // 5  # batches taken from this pool before
        chosen = [pool[(done * size + i) % len(pool)] for i in range(size)]
        return start, [torch.stack([w[k] for w in chosen]) for k in ("hidden", "frames", "corner")]


def visible(x: torch.Tensor, corner: torch.Tensor) -> torch.Tensor:
    """The part of every window that counts, [B, N, 3, SIZE, SIZE]."""
    return torch.stack([w[..., y : y + SIZE, x_ : x_ + SIZE] for w, (y, x_) in zip(x, corner.tolist(), strict=True)])


def main() -> None:
    config = common.settings(__doc__)
    context = common.start(config)
    net = PixelReadout()
    if config.init:
        net.load_state_dict(load_file(config.init))
    else:  # start without motion, and with the gate half open
        torch.nn.init.zeros_(net.motion[-1].weight)
        torch.nn.init.zeros_(net.motion[-1].bias)
    net = net.to(context.device, memory_format=torch.channels_last)
    model, ema = DistributedDataParallel(net, [context.device]), copy.deepcopy(net).requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.rate, betas=(0.9, 0.99), weight_decay=0.005)
    windows, perceptual = Windows(config.data, context, config.seed), perceptual_loss()

    for step in range(1, config.steps + 1):
        start, (hidden, frames, corner) = windows.batch(step, config.batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            made, _ = model(hidden, None, start)
        # A clip starts with one frame. Inside a clip the first latent frame only gives the state for the second.
        made, real = visible(made[:, -frames.shape[1] :], corner), visible(frames.float() / 127.5 - 1, corner)
        error = (made - real).abs().mean()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            look = perceptual(made.flatten(0, 1).clamp(-1, 1), real.flatten(0, 1)).float().mean()
        (error + config.perceptual * look).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = config.rate * min(1.0, step / config.warmup)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(1 - config.ema, 2 / (step + 1)))
        if step % config.log_every == 0 or step == 1:
            common.report(context, config, step, error=error, perceptual=look, norm=norm, start=float(start))
        if step % config.save_every == 0 or step == config.steps:
            if context.rank == 0:
                state = {k: v.float().contiguous() for k, v in ema.state_dict().items()}
                save_file(state, Path(config.out) / f"readout_{step:06d}.safetensors", {"format": "pt"})
            dist.barrier()


if __name__ == "__main__":
    main()
