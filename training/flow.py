# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stages 1 and 2: flow matching with structure in the token sequence.

Stage 1 turns Wan2.2-TI2V-5B into a renderer that sees the whole clip. Stage 2 makes it causal: every chunk of three
latent frames has its own noise level and reads earlier chunks from a slightly noisy copy of the real clip.

    torchrun --nproc-per-node 8 -m training.flow training/configs/stage1.yaml
    torchrun --nproc-per-node 8 -m training.flow training/configs/stage2.yaml
"""

from __future__ import annotations

from pathlib import Path

import torch

from pixrenderer.models.encoders import AppearanceEncoder

from . import common
from .align import VisionEncoder, alignment_loss
from .data import Clips, Conditions
from .model import Renderer


def draw_levels(count: int, device: torch.device, shift: float = 5.0) -> torch.Tensor:
    """Noise levels in (0, 1], evenly drawn from 1000 steps and shifted towards noise."""
    level = torch.randint(1, 1001, (count,), device=device) / 1000
    return shift * level / (1 + (shift - 1) * level)


def per_chunk(values: torch.Tensor, frames: int, chunk: int = 3) -> torch.Tensor:
    return values.repeat_interleave(chunk)[:frames]


def add_noise(clean: torch.Tensor, noise: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """Mix a clip with noise, with one level per frame."""
    return torch.lerp(clean.float(), noise, level.view(1, 1, -1, 1, 1))


def main() -> None:
    config = common.settings(__doc__)
    context = common.start(config)
    device, causal = context.device, config.layout == "history"

    transformer = common.load_transformer(config.weights, head="linear")
    structure_encoder = common.load_encoder(config.structure_encoder)
    model = Renderer(transformer, structure_encoder, align_layer=config.align_layer).float()
    head = Path(config.weights) / "align.safetensors"
    if head.exists():  # stage 2 goes on with the alignment head of stage 1
        model.align.load_state_dict(common.load_file(head))
    model = common.shard(model, context).train()
    vision = VisionEncoder(config.vision_encoder).to(device).eval().requires_grad_(False)
    appearance = common.frozen(common.load_encoder(config.appearance_encoder, AppearanceEncoder), device)
    empty = common.load_file(config.empty_text)["text"]
    clips, conditions = Clips(config, context), Conditions(config, context, appearance, empty)

    # What is new to Wan2.2 learns faster than the transformer.
    new = ("structure_encoder.", "align.", "role_embedding", "no_reference", "no_structure")
    named = [(any(k in name for k in new), p) for name, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for fresh, p in named if not fresh], "base": config.rate, "warmup": config.warmup},
        {"params": [p for fresh, p in named if fresh], "base": config.rate_new, "warmup": config.warmup_new},
    ]
    optimizer = torch.optim.AdamW(groups, lr=config.rate, betas=(0.9, 0.95), weight_decay=0.01)
    ema = common.Average(model, config.ema, "warm")

    for step in range(1, config.steps + 1):
        for group in optimizer.param_groups:
            factor = common.learning_rate(step - 1, group["warmup"], config.decay_from, config.decay_steps)
            group["lr"] = group["base"] * factor
        flow_total = align_total = 0.0
        for _ in range(config.accumulate):
            sample = clips.next()
            clean, condition = conditions(sample)
            frames = clean.shape[2]
            noise = torch.randn_like(clean, dtype=torch.float32)
            if causal:
                level = per_chunk(draw_levels((frames + 2) // 3, device), frames)
                past = per_chunk(config.history_noise * torch.rand((frames + 2) // 3, device=device), frames)
                extra = {"history": add_noise(clean, torch.randn_like(noise), past), "history_time": past}
            else:
                level, extra = draw_levels(1, device).expand(frames), {}
            aligned_frames = list(range(0, 4 * len(sample["align"]), 4))
            velocity, features = model(
                add_noise(clean, noise, level), level, condition, layout=config.layout, align_frames=aligned_frames,
                **extra,
            )
            flow = condition.mean((velocity - (noise - clean.float())).square())
            align = alignment_loss(features, vision(sample["align"].to(device), transformer.grid))
            ((flow + config.align_weight * align) / config.accumulate).backward()
            flow_total += float(flow) / config.accumulate
            align_total += float(align) / config.accumulate
        norm = common.update(model, optimizer, 1.0)
        ema.update(step)
        if step % config.log_every == 0 or step == 1:
            common.report(context, config, step, flow=flow_total, align=align_total, norm=norm)
        if step % config.save_every == 0 or step == config.steps:
            with ema.applied():
                common.save(model, Path(config.out) / f"step_{step:06d}", context, getattr(torch, config.precision))


if __name__ == "__main__":
    main()
