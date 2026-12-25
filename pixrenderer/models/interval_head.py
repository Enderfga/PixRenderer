# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from AnyFlow 2.0 (https://github.com/NVlabs/AnyFlow, AnyFlow2.0).
# Changes: attached to the Wan2.2 output layer, with one interval for every latent frame.
"""Output head that predicts the average velocity over an interval of the sampling trajectory."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import modulate


class IntervalHead(nn.Module):
    """Projects hidden states to the mean velocity between two times.

    The projection is a weighted sum of `num_basis` linear maps. Each map belongs to a triangular basis function on the
    unshifted time axis, and its weight is the average of that function over the interval, measured in shifted time.
    The averages have a closed form, so any interval is predicted with a single evaluation of the network.
    """

    def __init__(self, dim: int, out_dim: int, num_basis: int = 128, shift: float = 5.0):
        super().__init__()
        self.num_basis, self.shift = num_basis, shift
        self.in_features, self.out_features = dim, out_dim
        self.basis_proj = nn.Linear(dim, out_dim * num_basis)

    def _progress(self, time: torch.Tensor) -> torch.Tensor:
        """Unshifted progress in [0, 1] (0 is noise, 1 is data) of a model time in [0, 1000]."""
        sigma = time.double() / 1000.0
        return (1.0 - sigma / (self.shift - (self.shift - 1.0) * sigma)).clamp(0.0, 1.0)

    def coefficients(self, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
        """Weights of the basis maps for intervals start -> end, given as model times. Shape [..., num_basis]."""
        a, b = torch.broadcast_tensors(self._progress(start), self._progress(end))
        gap = 1.0 / (self.num_basis - 1)
        centers = torch.linspace(0.0, 1.0, self.num_basis, device=a.device, dtype=a.dtype)
        k = self.shift - 1.0

        def segment(left: torch.Tensor, right: torch.Tensor, slope: float, at_left: torch.Tensor) -> torch.Tensor:
            """Integral over [left, right] of a linear function against the density of shifted time."""
            length = (right - left).clamp_min(0.0)
            z = 1.0 + k * (1.0 - left)
            mass = self.shift * length / (z * (z - k * length))
            beta = k * length / z
            small = beta.abs() < 1e-3
            safe = torch.where(small, torch.full_like(beta, 0.5), beta)
            mean = (safe + (1.0 - safe) * torch.log1p(-safe)) / safe.square()
            mean = torch.where(small, 0.5 + beta / 6.0 + beta.square() / 12.0 + beta.pow(3) / 20.0, mean)
            return mass * (at_left + slope * length * mean)

        left, right = torch.maximum(a[..., None], centers - gap), torch.minimum(b[..., None], centers)
        rising = segment(left, right, 1.0 / gap, 1.0 + (left - centers) / gap)
        left, right = torch.maximum(a[..., None], centers), torch.minimum(b[..., None], centers + gap)
        falling = segment(left, right, -1.0 / gap, 1.0 - (left - centers) / gap)

        total = self.shift * (b - a) / ((1.0 + k * (1.0 - a)) * (1.0 + k * (1.0 - b)))
        average = (rising + falling) / torch.where(total == 0.0, torch.ones_like(total), total)[..., None]
        point = (1.0 - (a.float()[..., None] - centers.float()).abs() * (self.num_basis - 1)).clamp_min(0.0)
        return torch.where(((b - a) < 1e-6)[..., None], point.double(), average).float()

    def contract(self, coefficients: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The linear map of each interval: weights [..., out, in] and biases [..., out]."""
        weight, bias = self.basis_proj.weight, self.basis_proj.bias
        c = coefficients.to(weight.dtype)
        w = torch.einsum("...k,kdc->...dc", c, weight.view(self.num_basis, self.out_features, self.in_features))
        return w, torch.einsum("...k,kd->...d", c, bias.view(self.num_basis, self.out_features))

    def forward(self, hidden: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
        """hidden [batch, frames, tokens, dim] with one interval per frame, [batch, frames] each."""
        weight, bias = self.contract(self.coefficients(start, end))
        return torch.einsum("bfsc,bfdc->bfsd", hidden, weight) + bias[:, :, None]


class Head(nn.Module):
    """Wan2.2's modulated output layer with the interval head as its projection."""

    def __init__(self, dim: int, out_dim: int, eps: float, num_basis: int, shift: float):
        super().__init__()
        self.eps = eps
        self.head = IntervalHead(dim, out_dim, num_basis, shift)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def features(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Normalized and modulated hidden states, the input of the projection."""
        shift, scale = (self.modulation[:, None] + time[:, :, None]).unbind(2)
        return modulate(F.layer_norm(x.float(), x.shape[-1:], eps=self.eps).type_as(x), shift, scale)

    def forward(self, x: torch.Tensor, time: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
        """x [batch, tokens, dim], with the time embedding [batch, frames, dim] and the interval of every frame."""
        return self.head(self.features(x, time).unflatten(1, (time.shape[1], -1)), start, end)
