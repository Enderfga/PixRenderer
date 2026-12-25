# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The two light pixel encoders that take the place of a 3D VAE at the input.

Both share one causal convolutional design: a lossless pixel unshuffle, two stages that halve space and time, and an
output on the 16 x 16 x 4 token grid of the transformer. The structure encoder reads the structure video chunk by chunk
with a small temporal cache. The appearance encoder reads a single reference frame.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pixel_unshuffle(x: torch.Tensor, factor: int = 4) -> torch.Tensor:
    """[B, C, T, H, W] -> [B, C * factor^2, T, H / factor, W / factor]."""
    b, c, t, h, w = x.shape
    x = x.view(b, c, t, h // factor, factor, w // factor, factor)
    return x.permute(0, 1, 4, 6, 2, 3, 5).reshape(b, c * factor**2, t, h // factor, w // factor)


class ChannelNorm(nn.Module):
    """RMS normalization over channels. Frames never see each other's statistics, so it is safe for streaming."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, dim, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.float().pow(2).mean(dim=1, keepdim=True).add(self.eps).rsqrt().to(x.dtype)
        return x * scale * self.weight


class TemporalCache:
    """The last frames every causal layer needs from the previous chunk. Layers use their slots in a fixed order."""

    def __init__(self):
        self.slots: list[torch.Tensor] = []
        self.cursor = 0
        self.first = True

    def extend(self, x: torch.Tensor, keep: int) -> torch.Tensor:
        """Prepend the frames of the previous chunk (the first frame, repeated, at the start) and keep the last ones."""
        if self.first:
            x = torch.cat([x[:, :, :1].expand(-1, -1, 2, -1, -1), x], dim=2)
            self.slots.append(x[:, :, -keep:].clone())
        else:
            x = torch.cat([self.slots[self.cursor], x], dim=2)
            self.slots[self.cursor] = x[:, :, -keep:].clone()
        self.cursor += 1
        return x

    def end_chunk(self) -> None:
        self.cursor, self.first = 0, False


class TemporalMix(nn.Module):
    """Depthwise causal convolution over three frames, then a channel mix."""

    def __init__(self, dim: int):
        super().__init__()
        self.dw_time = nn.Conv3d(dim, dim, kernel_size=(3, 1, 1), groups=dim)
        self.pw = nn.Conv3d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor, cache: TemporalCache) -> torch.Tensor:
        return self.pw(F.silu(self.dw_time(cache.extend(x, keep=2))))


class Downsample(nn.Module):
    """Halves height, width and time, optionally with an averaging shortcut. A stream's first frame stays on its own."""

    def __init__(self, dim: int, out_dim: int, shortcut: bool):
        super().__init__()
        self.out_dim = out_dim
        self.spatial_conv = nn.Conv2d(dim, out_dim, kernel_size=3, stride=2)
        self.time_conv = nn.Conv3d(out_dim, out_dim, kernel_size=(3, 1, 1), stride=(2, 1, 1))
        self.short_time = None
        if shortcut:  # the mean of two frames, not trained
            self.short_time = nn.Conv3d(dim, dim, kernel_size=(2, 1, 1), stride=(2, 1, 1), groups=dim, bias=False)
            nn.init.constant_(self.short_time.weight, 0.5).requires_grad_(False)

    def _shortcut(self, x: torch.Tensor) -> torch.Tensor:
        x = self.short_time(x)
        b, c, t, h, w = x.shape
        x = x.view(b, c, t, h // 2, 2, w // 2, 2).permute(0, 1, 4, 6, 2, 3, 5)
        return x.reshape(b, self.out_dim, -1, t, h // 2, w // 2).mean(dim=2)

    def forward(self, x: torch.Tensor, cache: TemporalCache) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y = self.spatial_conv(F.pad(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), (0, 1, 0, 1)))
        y = y.unflatten(0, (b, t)).permute(0, 2, 1, 3, 4).contiguous()
        pairs = torch.cat([x[:, :, :1], x], dim=2) if cache.first else x
        y = self.time_conv(cache.extend(y, keep=1))
        return y if self.short_time is None else y + self._shortcut(pairs)


class SpatialBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.conv1 = nn.Conv3d(dim, dim, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.norm2 = ChannelNorm(dim)
        self.conv2 = nn.Conv3d(dim, dim, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class CausalBlock(nn.Module):
    """Two spatial convolutions and a causal temporal mix, modulated by a learned embedding."""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.spatial1 = nn.Conv3d(dim, dim, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.norm2 = ChannelNorm(dim)
        self.spatial2 = nn.Conv3d(dim, dim, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.time_mix = TemporalMix(dim)
        self.film = nn.Linear(cond_dim, dim * 2)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor, cache: TemporalCache) -> torch.Tensor:
        scale, shift = self.film(embedding)[..., None, None, None].chunk(2, dim=1)
        y = self.spatial1(F.silu(self.norm1(x) * (1.0 + scale) + shift))
        y = self.spatial2(F.silu(self.norm2(y)))
        return x + self.time_mix(y, cache)


class PixelEncoder(nn.Module):
    """Shared trunk of the two encoders."""

    def __init__(self, dims: tuple[int, int, int], shortcut: bool, cond_dim: int = 64):
        super().__init__()
        c0, c1, c2 = dims
        self.mode_emb = nn.Parameter(torch.zeros(1, cond_dim))
        self.stem_in = nn.Conv3d(48, c0, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.stage0 = nn.ModuleList([SpatialBlock(c0) for _ in range(2)])
        self.down1 = Downsample(c0, c1, shortcut)
        self.stage1 = nn.ModuleList([CausalBlock(c1, cond_dim) for _ in range(2)])
        self.down2 = Downsample(c1, c2, shortcut)
        self.stage2 = nn.ModuleList([CausalBlock(c2, cond_dim) for _ in range(3)])
        self.out_norm = ChannelNorm(c2)

    def trunk(self, pixels: torch.Tensor, cache: TemporalCache) -> torch.Tensor:
        """pixels [B, 3, T, H, W] in [-1, 1]. T is 1 + 4n for the first chunk of a stream and 4n afterwards."""
        x = self.stem_in(pixel_unshuffle(pixels.to(self.stem_in.weight.dtype)))
        embedding = self.mode_emb.expand(len(x), -1)
        for block in self.stage0:
            x = block(x)
        x = self.down1(x, cache)
        for block in self.stage1:
            x = block(x, embedding, cache)
        x = self.down2(x, cache)
        for block in self.stage2:
            x = block(x, embedding, cache)
        return F.silu(self.out_norm(x))


class StructureEncoder(PixelEncoder):
    """Structure video to structure latents, [B, 3, 1 + 4n, H, W] -> [B, 48, 1 + n, H / 16, W / 16]."""

    def __init__(self, dims: tuple[int, int, int] = (64, 128, 256)):
        super().__init__(dims, shortcut=True)
        self.head_time = TemporalMix(dims[-1])
        self.head_ctrl = nn.Conv3d(dims[-1], 48, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, pixels: torch.Tensor, cache: TemporalCache | None = None) -> torch.Tensor:
        """Pass the same cache for all chunks of a stream. Chunk by chunk gives the result of the whole video."""
        cache = TemporalCache() if cache is None else cache
        x = self.head_time(self.trunk(pixels, cache), cache)
        cache.end_chunk()
        return self.head_ctrl(x).clamp(-8.0, 8.0)


class AppearanceEncoder(PixelEncoder):
    """One reference frame to one latent frame, [B, 3, 1, H, W] -> [B, 48, 1, H / 16, W / 16]."""

    def __init__(self, dims: tuple[int, int, int] = (96, 192, 384)):
        super().__init__(dims, shortcut=False)
        self.head_ref = nn.Conv3d(dims[-1], 48, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head_ref(self.trunk(pixels, TemporalCache()))
