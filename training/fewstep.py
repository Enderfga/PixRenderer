# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from AnyFlow 2.0 (https://github.com/NVlabs/AnyFlow, AnyFlow2.0).
# Changes: rewritten for a renderer with structure tokens, causal layouts and structure guidance.
"""Stage 3: from many steps to four, with the training method of AnyFlow 2.0.

The student predicts the mean velocity over any interval of a trajectory. It walks its own four-step trajectory, one
interval per training step, and learns from two losses at every stop:

    trajectory   at a random point of the interval and at its mirror point, its velocity has to be that of the
                 guided teacher
    matching     the clip it is heading for has to look like the teacher's, as judged against a critic that learns
                 the distribution of the student

    torchrun --nproc-per-node 8 -m training.fewstep training/configs/stage3.yaml
    torchrun --nproc-per-node 8 -m training.fewstep training/configs/stage3_offline.yaml
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch

from pixrenderer.models.encoders import AppearanceEncoder

from . import common
from .data import Clips, Conditions
from .losses import guided, matching_gradient, matching_loss
from .model import Condition, Renderer


def shifted(raw: torch.Tensor, shift: float = 5.0) -> torch.Tensor:
    """Noise level of a raw time, both in [0, 1]."""
    return shift * raw / (1 + (shift - 1) * raw)


def raw_times(steps: int, last_step: float, device: torch.device) -> torch.Tensor:
    """The raw times of the sampling steps. The last step is `last_step` as long as the others."""
    raw = 1 - torch.arange(steps, dtype=torch.float64, device=device) / (steps - 1 + last_step)
    return torch.cat([raw, raw.new_zeros(1)]).float()


def between(low: torch.Tensor, high: torch.Tensor, at: float) -> torch.Tensor:
    return (low + at * (high - low)).clamp(torch.nextafter(low, high), torch.nextafter(high, low))


@dataclass
class Walk:
    """Where a network is on its trajectory. The clip and its condition stay until the trajectory is finished."""

    step: int = 0
    x: torch.Tensor | None = None
    clean: torch.Tensor | None = None
    condition: Condition | None = None


class Trajectories:
    """The student's own trajectories. The student and the critic each follow one."""

    def __init__(self, config, context, structure_encoder, appearance, times: torch.Tensor):
        self.config, self.times = config, times
        self.clips, self.conditions = Clips(config, context), Conditions(config, context, appearance)
        self.structure_encoder = structure_encoder

    @torch.no_grad()
    def advance(self, walk: Walk) -> None:
        if walk.x is None or walk.step == len(self.times) - 1:
            walk.clean, condition = self.conditions(self.clips.next())
            if condition.structure is not None:
                condition.structure = self.structure_encoder(condition.structure)
                condition.noise = torch.randn_like(condition.structure, dtype=torch.float32)
            walk.condition, walk.step = condition, 0
            walk.x = torch.randn_like(walk.clean, dtype=torch.float32)
        walk.x = walk.condition.pin(walk.x)

    def past(self, walk: Walk) -> dict:
        """The earlier chunks a causal student reads: the real clip with a trace of noise."""
        if self.config.layout == "clip":
            return {"layout": "clip"}
        level = self.config.history_noise
        noise = torch.randn_like(walk.clean, dtype=torch.float32)
        history = ((1 - level) * walk.clean.float() + level * noise).to(walk.clean.dtype)
        time = noise.new_full((history.shape[2],), level)
        return {"layout": "history", "history": history, "history_time": time}


def main() -> None:
    config = common.settings(__doc__)
    context = common.start(config)
    device = context.device
    if config.save_every % config.sampling_steps:
        raise SystemExit("save_every has to be a multiple of sampling_steps, so that no trajectory is cut")

    def network(head: str) -> Renderer:
        return Renderer(common.load_transformer(config.weights, head))

    teacher = common.shard(network("linear").requires_grad_(False), context).eval()
    student, critic = network("interval"), network("interval")
    common.add_adapters(student, config.rank, config.seed)
    common.add_adapters(critic, config.rank, config.seed + 1)
    student, critic = common.shard(student, context), common.shard(critic, context)
    encoder = Path(config.weights) / "structure_encoder.safetensors"
    structure_encoder = common.frozen(common.load_encoder(encoder), device)
    appearance = common.frozen(common.load_encoder(config.appearance_encoder, AppearanceEncoder), device)
    negative = common.load_file(config.negative_text)["text"].to(device)

    options = {"lr": config.rate, "betas": tuple(config.betas), "weight_decay": config.weight_decay}
    optimizers = [torch.optim.AdamW(common.trainable(m), **options) for m in (student, critic)]
    ema = common.Average(student, config.ema, "power")
    times = raw_times(config.sampling_steps, config.last_step, device)
    walks = Trajectories(config, context, structure_encoder, appearance, times)
    draw: random.Random = context.random

    @torch.no_grad()
    def teach(x: torch.Tensor, level: torch.Tensor, c: Condition, past: dict) -> torch.Tensor:
        """The velocity of the guided teacher."""
        level = level.expand(x.shape[2])
        full = teacher(x, level, c, **past)
        other = teacher(x, level, Condition(negative, c.reference, c.first, c.structure, c.strength, c.noise), **past)
        free = teacher(x, level, Condition(c.text, c.reference, c.first), **past)
        return guided(full, other, free, config.guide_text, config.guide_structure)

    def stop(walk: Walk, past: dict, learn: bool):
        """Take the student from the start t of an interval to a stop q inside it, and look ahead to the clean clip."""
        t, r = times[walk.step], times[walk.step + 1]
        q = between(r, t, draw.random())
        mirror = (t + r - q).clamp(torch.nextafter(r, t), torch.nextafter(t, r))
        t, r, q, mirror = (shifted(v) for v in (t, r, q, mirror))
        intervals = [(t, r), (t, q), (q, q)] + ([(t, mirror), (mirror, mirror)] if learn else [])
        velocity = student(walk.x, t.expand(walk.x.shape[2]), walk.condition, intervals=intervals, **past)
        at_q = walk.x - (t - q) * velocity[1]
        clean = walk.condition.pin(at_q - q * velocity[1])
        following = (walk.x - (t - r) * velocity[0]).detach()
        return (t, q, mirror), velocity, at_q.detach(), clean, following

    def renoise(walk: Walk, clean: torch.Tensor):
        """The clean clip with noise at a level from the same interval."""
        t, r = times[walk.step], times[walk.step + 1]
        level, noise = shifted(between(r, t, draw.random())), torch.randn_like(clean)
        return level, noise, (1 - level) * clean.detach() + level * noise

    generator, judge = Walk(), Walk()
    for step in range(1, config.steps + 1):
        # The student.
        student.train()
        walks.advance(generator)
        c, past = generator.condition, walks.past(generator)
        (t, q, mirror), velocity, at_q, clean, following = stop(generator, past, learn=True)
        at_mirror = (generator.x - (t - mirror) * velocity[3]).detach()
        trajectory = 0.5 * (
            c.mean((velocity[2] - teach(at_q, q, c, past)).square())
            + c.mean((velocity[4] - teach(at_mirror, mirror, c, past)).square())
        )
        matching = trajectory.new_zeros(())
        if step > config.matching_from:
            level, noise, noisy = renoise(generator, clean)
            with torch.no_grad():
                fake = critic(noisy, level.expand(noisy.shape[2]), c, intervals=[(t, q)], **past)[0]
            gradient = matching_gradient(c, noisy, level, noise, teach(noisy, level, c, past), fake)
            matching = matching_loss(c, clean, gradient)
        (trajectory + matching).backward()
        norm = common.update(student, optimizers[0], config.max_norm)
        ema.update(step)
        generator.x, generator.step = following, generator.step + 1

        # The critic, on a trajectory of its own.
        student.eval()
        walks.advance(judge)
        c, past = judge.condition, walks.past(judge)
        with torch.no_grad():
            (t, q, _), _, _, clean, following = stop(judge, past, learn=False)
        level, noise, noisy = renoise(judge, clean)
        fake = critic(noisy, level.expand(noisy.shape[2]), c, intervals=[(t, q)], **past)[0]
        error = c.mean((fake - (noise - clean)).square())
        error.backward()
        critic_norm = common.update(critic, optimizers[1], config.max_norm)
        judge.x, judge.step = following, judge.step + 1

        if step % config.log_every == 0 or step == 1:
            losses = {"trajectory": trajectory, "matching": matching, "critic": error}
            common.report(context, config, step, **losses, norm=norm, critic_norm=critic_norm)
        if step % config.save_every == 0 or step == config.steps:
            with ema.applied():
                common.save(student, Path(config.out) / f"step_{step:06d}", context)


if __name__ == "__main__":
    main()
