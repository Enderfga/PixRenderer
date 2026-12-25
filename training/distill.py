# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stage 4, second half: causal distillation on the student's own clips.

The student renders a clip chunk by chunk and reads its own earlier chunks, as at inference. A teacher and a critic
compare the finished clip as distributions, and the difference trains the student through one of its four steps.

The comparison is asymmetric. The student gets what a user would give it: any reference and a structure of any
strength. The teacher sees the same clip with its real first frame and the structure in full, so it can tell the student
how the clip should have looked.

    torchrun --nproc-per-node 8 -m training.distill training/configs/stage4_distill.yaml
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

from pixrenderer.models.encoders import AppearanceEncoder
from pixrenderer.schedule import interval_times

from . import common
from .data import Clips, Conditions
from .losses import guided, matching_gradient
from .model import Condition, Renderer

CHUNK = 3


def predict(student: Renderer, c: Condition, x: torch.Tensor, history: torch.Tensor, start: float, end: float):
    """The clean clip the student heads for on the interval start -> end. Only the last chunk of x is of interest."""
    a, b = (torch.tensor(v, dtype=torch.float32, device=x.device) for v in (start, end))
    frames = x.shape[2]
    past = {"layout": "history", "history": history}
    velocity = student(x, a.expand(frames), c.prefix(frames), intervals=[(a, b)], **past)[0]
    return x[:, :, -CHUNK:] - start * velocity[:, :, -CHUNK:]


@torch.no_grad()
def rollout(student: Renderer, c: Condition, frames: int, times: list[float], exit_step: int):
    """Render a clip chunk by chunk, up to step `exit_step` of the four.

    Returns the clean clip predicted at that step, and the noisy input of the step for every chunk.
    """
    size = (1, student.transformer.latent_dim, frames, *student.transformer.latent_size)
    device = c.text.device
    inputs = [torch.zeros(size, device=device) for _ in range(exit_step + 1)]
    clean = torch.zeros(size, device=device)
    for i in range(0, frames, CHUNK):
        x = torch.randn_like(clean[:, :, i : i + CHUNK])
        for step in range(exit_step + 1):
            x = x if i else c.pin(x)
            inputs[step][:, :, i : i + CHUNK] = x
            seen = slice(0, i + CHUNK)
            z = predict(student, c, inputs[step][:, :, seen], clean[:, :, seen], times[step], times[step + 1])
            z = z if i else c.pin(z)
            if step < exit_step:  # noise again, down to the level of the next step
                x = torch.lerp(z, torch.randn_like(z), times[step + 1])
        clean[:, :, i : i + CHUNK] = z
    return clean, inputs[exit_step]


def backpropagate(student, c, clean, inputs, gradient, start: float, end: float, tolerance: float = 0.02) -> float:
    """Repeat the last step of every chunk with gradients, and send `gradient` back through it, one chunk at a time.

    Earlier chunks are fixed. The step must give what it gave in the rollout, up to rounding.
    """
    error = torch.zeros((), device=clean.device)
    for i in range(0, clean.shape[2], CHUNK):
        chunk, seen = slice(i, i + CHUNK), slice(0, i + CHUNK)
        z = predict(student, c, inputs[:, :, seen], clean[:, :, seen], start, end)
        z = z if i else c.pin(z)
        error = torch.maximum(error, (z.detach() - clean[:, :, chunk]).abs().max())
        z.backward(gradient[:, :, chunk])
    if dist.is_initialized():
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
    if not error <= tolerance:
        raise ArithmeticError(f"the repeated step differs from the rollout by {float(error):.4f}")
    return float(error)


def main() -> None:
    config = common.settings(__doc__)
    context = common.start(config)
    device, frames = context.device, config.latents

    student = Renderer(common.load_transformer(config.student, head="interval"))
    teacher = Renderer(common.load_transformer(config.teacher, head="linear"))
    critic = Renderer(common.load_transformer(config.weights, head="linear"))
    common.add_adapters(student, config.rank, config.seed)
    common.add_adapters(critic, config.rank, config.seed + 1)
    common.load_adapters(critic, config.teacher)  # the critic starts out equal to the teacher
    student, critic = common.shard(student, context), common.shard(critic, context)
    teacher = common.shard(teacher.requires_grad_(False), context).eval()
    encoder = Path(config.weights) / "structure_encoder.safetensors"
    structure_encoder = common.frozen(common.load_encoder(encoder), device)
    appearance = common.frozen(common.load_encoder(config.appearance_encoder, AppearanceEncoder), device)
    negative = common.load_file(config.negative_text)["text"].to(device)
    shares = {k: v for k, v in config.shares.items() if k != "none"}  # every clip has a structure here
    clips, conditions = Clips(config, context, shares), Conditions(config, context, appearance)

    options = {"betas": (0.0, 0.999), "weight_decay": 0.0}
    optimizer = torch.optim.AdamW(common.trainable(student), lr=config.rate, **options)
    critic_optimizer = torch.optim.AdamW(common.trainable(critic), lr=config.critic_rate, **options)
    ema = common.Average(student, config.ema)
    times = interval_times(4, last_step=config.last_step)

    @torch.no_grad()
    def draw():
        """A condition, the teacher's view of it, and a clip the student has just rendered from it."""
        _, c, view = conditions(clips.next(), teacher=True)
        exact = structure_encoder(view.structure[:, :, : 4 * frames - 3])
        latents = exact if view.structure is c.structure else structure_encoder(c.structure[:, :, : 4 * frames - 3])
        c = replace(c, structure=latents, noise=torch.randn_like(latents, dtype=torch.float32))
        exit_step = context.shared.randrange(4)
        clean, inputs = rollout(student, c, frames, times, exit_step)
        level = torch.rand((), device=device)
        level = (5 * level / (1 + 4 * level)).clamp(0.02, 0.98)  # one level for the whole clip
        noise = torch.randn_like(clean)
        noisy = c.pin((1 - level) * clean + level * noise)
        return c, replace(view, structure=exact, noise=None), exit_step, clean, inputs, level, noise, noisy

    for step in range(1, config.steps + 1):
        critic_total = 0.0
        for _ in range(config.critic_steps):  # keep the critic close to what the student makes now
            c, _, _, clean, _, level, noise, noisy = draw()
            velocity = critic(noisy, level.expand(frames), c, layout="forcing")
            error = c.mean((velocity - (noise - clean)).square())
            error.backward()
            critic_norm = common.update(critic, critic_optimizer, 10.0)
            critic_total += float(error) / config.critic_steps

        c, view, exit_step, clean, inputs, level, noise, noisy = draw()
        time, forcing = level.expand(frames), {"layout": "forcing"}
        with torch.no_grad():
            fake = critic(noisy, time, c, **forcing)
            full = teacher(noisy, time, view, **forcing)
            other = teacher(noisy, time, replace(view, text=negative), **forcing)
            free = teacher(noisy, time, replace(view, structure=None), **forcing)
            # The looser the student may follow the structure, the less the teacher insists on it.
            real = guided(full, other, free, config.guide_text, config.guide_structure * c.strength)
            gradient = matching_gradient(c, noisy, level, noise, real, fake)
            if c.first:  # the given frame is not the student's work
                gradient[:, :, :1] = 0
            gradient = gradient / (gradient[:, :, :1].numel() * (frames - int(c.first)))
        error = backpropagate(student, c, clean, inputs, gradient, *times[exit_step : exit_step + 2])
        norm = common.update(student, optimizer, 10.0)
        ema.update(step)

        if step % config.log_every == 0 or step == 1:
            gap = (full - fake).abs().mean()
            common.report(
                context, config, step, critic=critic_total, gap=gap, norm=norm, critic_norm=critic_norm, repeat=error
            )
        if step % config.save_every == 0 or step == config.steps:
            with ema.applied():
                common.save(student, Path(config.out) / f"step_{step:06d}", context)


if __name__ == "__main__":
    main()
