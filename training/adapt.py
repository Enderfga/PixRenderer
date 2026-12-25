# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stage 4, first half: teach the multi-step causal model to judge clips that are noisy throughout.

The stage 2 model reads clean earlier chunks. To score a whole clip that a student has made, it has to read earlier
chunks at the noise level they have. A short run with an independent noise level for every chunk is enough. Its result
is the starting point of both the teacher and the critic of `training.distill`.

    torchrun --nproc-per-node 8 -m training.adapt training/configs/stage4_adapt.yaml
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from pixrenderer.models.encoders import AppearanceEncoder

from . import common
from .data import Clips, Conditions
from .flow import add_noise, per_chunk
from .model import Renderer


def main() -> None:
    config = common.settings(__doc__)
    context = common.start(config)
    device, frames = context.device, config.latents

    model = Renderer(common.load_transformer(config.weights, head="linear"))
    common.add_adapters(model, config.rank, config.seed)
    model = common.shard(model, context).train()
    encoder = Path(config.weights) / "structure_encoder.safetensors"
    structure_encoder = common.frozen(common.load_encoder(encoder), device)
    appearance = common.frozen(common.load_encoder(config.appearance_encoder, AppearanceEncoder), device)
    empty = common.load_file(config.empty_text)["text"]
    clips, conditions = Clips(config, context), Conditions(config, context, appearance, empty)
    optimizer = torch.optim.AdamW(common.trainable(model), lr=config.rate, betas=(0.9, 0.999), weight_decay=0.0)

    for step in range(1, config.steps + 1):
        clean, condition = conditions(clips.next())
        clean = clean[:, :, :frames]
        if condition.structure is not None:
            with torch.no_grad():
                latents = structure_encoder(condition.structure[:, :, : 4 * frames - 3])
            condition = replace(condition, structure=latents)
        level = torch.rand((frames + 2) // 3, device=device)
        level = per_chunk(5 * level / (1 + 4 * level), frames)
        noise = torch.randn_like(clean, dtype=torch.float32)
        velocity = model(add_noise(clean, noise, level), level, condition, layout="forcing")
        loss = condition.mean((velocity - (noise - clean.float())).square())
        loss.backward()
        norm = common.update(model, optimizer, 10.0)
        if step % config.log_every == 0 or step == 1:
            common.report(context, config, step, flow=loss, norm=norm)
        if step % config.save_every == 0 or step == config.steps:
            common.save(model, Path(config.out) / f"step_{step:06d}", context)


if __name__ == "__main__":
    main()
