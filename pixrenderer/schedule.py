# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
#
# The interval grid follows AnyFlow 2.0 (https://github.com/NVlabs/AnyFlow, AnyFlow2.0).
"""Sampling times of the few-step renderer."""

from __future__ import annotations

import torch


def interval_times(num_steps: int = 4, shift: float = 5.0, last_step: float = 0.1) -> list[float]:
    """The times 1 = t_0 > ... > t_n = 0 whose intervals the renderer steps through. 1 is noise and 0 is data.

    The times are evenly spaced before the shift, except that the last interval is only `last_step` as long as the
    others.
    """
    raw = 1.0 - torch.arange(num_steps, dtype=torch.float64) / (num_steps - 1 + last_step)
    raw = torch.cat([raw, raw.new_zeros(1)]).float()
    return (shift * raw / (1.0 + (shift - 1.0) * raw)).tolist()
