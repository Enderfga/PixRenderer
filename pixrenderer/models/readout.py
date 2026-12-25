# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The pixel readout that takes the place of a 3D VAE at the output.

It turns the hidden states of the last transformer block directly into frames. Every token gives an 8 x 8 x 4 patch of
features, or 4 x 4 x 4 in the 4K refiner, whose tokens are half as wide. A small convolutional network then upsamples
them twice, and blends each frame with the features of the frame before it, aligned by a predicted motion field.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(dim: int, out_dim: int, dilation: int = 1) -> nn.Conv2d:
    return nn.Conv2d(dim, out_dim, 3, padding=dilation, dilation=dilation, padding_mode="replicate")


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        self.layers = nn.Sequential(_conv(dim, dim, dilation), nn.SiLU(), _conv(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.25 * self.layers(x)


def _stage(dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(_conv(dim, out_dim), *[ResidualBlock(out_dim) for _ in range(3)])


def _warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample x at positions displaced by flow (x and y, in feature pixels)."""
    _, _, h, w = x.shape
    row = torch.arange(h, dtype=torch.float32, device=x.device).view(1, h, 1)
    col = torch.arange(w, dtype=torch.float32, device=x.device).view(1, 1, w)
    grid = torch.stack(
        [(col + 0.5 + flow[:, 0]) * (2.0 / w) - 1, (row + 0.5 + flow[:, 1]) * (2.0 / h) - 1], dim=-1
    )
    return F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).to(x.dtype)


class PixelReadout(nn.Module):
    def __init__(self, dim: int = 3072, patch_dim: int = 32, grid_dim: int = 96, half_dim: int = 64, side: int = 8):
        super().__init__()
        self.patch_dim, self.side = patch_dim, side
        self.norm = nn.LayerNorm(dim)
        self.project = nn.Linear(dim, 4 * side * side * patch_dim)
        self.encode = nn.Sequential(
            _conv(patch_dim, grid_dim), ResidualBlock(grid_dim), ResidualBlock(grid_dim), ResidualBlock(grid_dim, 2)
        )
        self.motion = nn.Sequential(
            _conv(grid_dim * 2, grid_dim // 2), nn.SiLU(), _conv(grid_dim // 2, grid_dim // 2, 2), nn.SiLU(),
            _conv(grid_dim // 2, 3),
        )
        self.align = _conv(grid_dim, grid_dim)
        self.mix = nn.Sequential(*[ResidualBlock(grid_dim) for _ in range(3)])
        self.half_grid = _stage(grid_dim, half_dim)
        self.native = _stage(half_dim, patch_dim)
        self.rgb = _conv(patch_dim, 3)

    def _patches(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B, T, H, W, dim] tokens to [B, 4T, patch_dim, side * H, side * W] features."""
        (b, t, h, w, _), s = tokens.shape, self.side
        x = self.project(self.norm(tokens)).view(b, t, h, w, 4, self.patch_dim, s, s)
        return x.permute(0, 1, 4, 5, 2, 6, 3, 7).reshape(b, 4 * t, self.patch_dim, s * h, s * w)

    def forward(self, tokens: torch.Tensor, previous: torch.Tensor | None = None, start: bool | None = None):
        """tokens [B, T, H, W, dim] of T consecutive latent frames, and the state returned by the last call.

        The first latent frame of a stream gives one video frame and every other one gives four. Returns frames
        [B, N, 3, 4 * side * H, 4 * side * W] in [-1, 1] (not clamped) and the state for the next call. Without a state
        the tokens are taken as the start of a stream, unless `start` is False: training windows are cut from the inside
        of a clip.
        """
        x = self._patches(tokens)
        if previous is None and start is not False:
            x = x[:, 3:]
        b, n = x.shape[:2]
        current = self.encode(x.flatten(0, 1))
        sequence = current.unflatten(0, (b, n))
        before = sequence[:, 0] if previous is None else previous
        old = torch.cat([before[:, None], sequence[:, :-1]], dim=1).flatten(0, 1)
        motion = self.motion(torch.cat([current, old], dim=1)).float()
        update = self.align(_warp(old, 24 * torch.tanh(motion[:, :2] / 24)) - current)
        gate = motion[:, 2:].sigmoid()
        if previous is None:  # the first frame has nothing to look back to
            gate = gate * (torch.arange(n, device=x.device).repeat(b) > 0)[:, None, None, None]
        x = self.mix(current + gate.to(update.dtype) * update)
        x = torch.cat([self._upsample(frame) for frame in x.split(1)])  # one frame at a time, to save memory
        return x.float().unflatten(0, (b, n)), sequence[:, -1].clone()

    def _upsample(self, x: torch.Tensor) -> torch.Tensor:
        """Features at a quarter of the output size to pixels."""
        x = self.half_grid(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return self.rgb(self.native(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)))

    def decode(self, tokens: torch.Tensor, previous: torch.Tensor | None = None):
        """Read out one stream, latent frame by latent frame. Takes tokens [1, T, H, W, dim], returns [N, 3, ...]."""
        frames = []
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
            for item in tokens.split(1, dim=1):
                video, previous = self(item, previous)
                frames.append(video[0])
        return torch.cat(frames), previous
