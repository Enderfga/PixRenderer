# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
#
# The matching gradient and its loss are adapted from AnyFlow 2.0 (https://github.com/NVlabs/AnyFlow, AnyFlow2.0).
# Changes: masked means over the rendered part of a clip. The guidance is ours.
"""Guidance of the teacher and the distribution matching gradient, shared by stages 3 and 4."""

from __future__ import annotations

import torch

from .model import Condition


def guided(full: torch.Tensor, negative: torch.Tensor, free: torch.Tensor, text: float, structure: float):
    """Teacher velocity with two contrasts: against a negative prompt, and against leaving the structure out."""
    return negative + text * (full - negative) + structure * (full - free)


def matching_gradient(
    condition: Condition,
    noisy: torch.Tensor,
    time: torch.Tensor,
    noise: torch.Tensor,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> torch.Tensor:
    """The direction that moves a clean clip towards the teacher's distribution.

    `real` and `fake` are the velocities of the teacher and of the critic for the clip at noise level `time`. Their
    difference as scores is divided by how far the teacher's score is from that of the noise that was really added.
    """
    s = time.float().clamp_min(1e-6)
    real_score = -(noisy + (1.0 - s) * real) / s
    fake_score = -(noisy + (1.0 - s) * fake) / s
    scale = condition.mean((-noise / s - real_score).abs()).clamp_min(1e-6)
    return torch.nan_to_num((fake_score - real_score) / scale)


def matching_loss(condition: Condition, clean: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    """A loss on the clean clip whose gradient is `gradient`, averaged over the rendered values."""
    clean = clean.double()
    return (0.5 * condition.mean((clean - (clean - gradient.double()).detach()).square())).float()
