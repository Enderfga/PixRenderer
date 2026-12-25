# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashVSR (https://github.com/OpenImagingLab/FlashVSR, diffsynth/models/wan_video_dit.py and
# examples/WanVSR/utils/utils.py) by Junhao Zhuang et al., which builds on DiffSynth-Studio
# (https://github.com/modelscope/DiffSynth-Studio), Copyright 2023 Zhongjie Duan.
# Changes: only the one-step streaming path is kept; its prompt and its noise level never change, so what follows from
# them is stored instead of computed; the history has a fixed size; our readout takes the place of the decoder.
"""The 4K refiner: the transformer of FlashVSR-v1.1 with our pixel readout as its output."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import TemporalCache, pixel_unshuffle
from .layers import Block, RotaryEmbedding
from .readout import PixelReadout

# Attention works on windows of 2 latent frames x 8 rows x 8 columns, which are 128 tokens.
FRAMES, SIDE, TOKENS = 2, 8, 128
HISTORY = 3  # how many windows of time a query sees before its own
REACH = 5  # how many windows a query sees to every side
BUDGET = 2.0 * 768 * 1280  # sets how many pairs of windows are read. It does not grow with the size of the picture


def split_windows(x: torch.Tensor, frames: int, height: int, width: int) -> torch.Tensor:
    """Tokens in the order of the video, [1, heads, tokens, dim], to [heads, windows, 128, dim]."""
    _, heads, _, dim = x.shape
    x = x.view(heads, frames // FRAMES, FRAMES, height // SIDE, SIDE, width // SIDE, SIDE, dim)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(heads, -1, TOKENS, dim)


def join_windows(x: torch.Tensor, frames: int, height: int, width: int) -> torch.Tensor:
    """The inverse of `split_windows`, for [1, heads, tokens, dim] in the order of windows."""
    _, heads, _, dim = x.shape
    x = x.view(heads, frames // FRAMES, height // SIDE, width // SIDE, FRAMES, SIDE, SIDE, dim)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(1, heads, -1, dim)


def nearby(rows: int, columns: int, device: torch.device) -> torch.Tensor:
    """Which windows of a frame lie within reach of each other, [rows * columns, rows * columns]."""
    row = torch.arange(rows, device=device).repeat_interleave(columns)
    column = torch.arange(columns, device=device).repeat(rows)
    return ((row[:, None] - row).abs() <= REACH) & ((column[:, None] - column).abs() <= REACH)


def choose_windows(query: torch.Tensor, key: torch.Tensor, near: torch.Tensor, pairs: int) -> torch.Tensor:
    """For every head and every window of queries, the windows of keys that are read.

    Windows are compared by their mean query and key, [heads, windows, dim]. For every window of time of the queries,
    the pairs within reach that score higher than number `pairs` are kept. Returns [heads, query windows, key windows].
    """
    heads, n, dim = query.shape
    reach = near.repeat(n // len(near), key.shape[1] // len(near))
    score = (query @ key.transpose(1, 2) / math.sqrt(dim)).float().masked_fill(~reach, -math.inf).softmax(-1)
    flat = score.reshape(heads * (n // len(near)), -1)
    limit = flat.topk(min(pairs, flat.shape[1])).values[:, -1:]
    return (flat > limit).view_as(score)


@functools.cache
def _flex_attention():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False)


def sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """Attention of every window of queries to the windows of keys chosen for it.

    q, k and v are [heads, windows, 128, dim] and `chosen` is what `choose_windows` returns. Returns
    [1, heads, tokens, dim] in the order of windows.
    """
    q, k, v = (x.flatten(1, 2)[None] for x in (q, k, v))
    if q.device.type != "cuda":  # the same thing with a full mask, for small tests
        mask = chosen.repeat_interleave(TOKENS, 1).repeat_interleave(TOKENS, 2)[None]
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).nan_to_num()  # zero where nothing is read
    from torch.nn.attention.flex_attention import BlockMask

    count = chosen.sum(-1, dtype=torch.int32)[None]
    order = chosen.int().argsort(dim=-1, descending=True, stable=True).int()[None]

    def read(batch, head, query, key):
        return chosen[head, query // TOKENS, key // TOKENS]

    # the first pair of arguments lists the windows that are read in part, which there are none of
    mask = BlockMask.from_kv_blocks(torch.zeros_like(count), order, count, order, BLOCK_SIZE=TOKENS, mask_mod=read)
    return _flex_attention()(q, k, v, block_mask=mask)


class RefinerBlock(Block):
    """A transformer block of FlashVSR. The keys and values of its prompt are stored, not the layers that make them."""

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float, prompt_tokens: int):
        super().__init__(dim, ffn_dim, num_heads, eps)
        del self.cross_attn.k, self.cross_attn.v, self.cross_attn.norm_k
        for name in ("prompt_keys", "prompt_values"):
            self.register_buffer(name, torch.zeros(1, num_heads, prompt_tokens, dim // num_heads))

    def forward(self, x: torch.Tensor, table: torch.Tensor, shape: tuple[int, int, int], near: torch.Tensor, pairs: int,
                past: list[torch.Tensor], store: torch.device) -> torch.Tensor:
        """The tokens x [1, tokens, dim] of the current frames after this block.

        `past` holds the keys and values of the last windows of time, the oldest first. The current ones take the place
        of the oldest.
        """
        q, k, v, rest = self.project(x, x.new_zeros(1, 1, 6, 1), table)
        q, k, v = (split_windows(part, *shape) for part in (q, k, v))
        new = torch.stack([k, v])
        k, v = torch.cat([*(old.to(x.device, non_blocking=True) for old in past), new], dim=2)
        attended = sparse_attention(q, k, v, choose_windows(q.mean(2), k.mean(2), near, pairs))
        for part in new.split(len(near), dim=2):
            full, pin = len(past) == HISTORY, x.is_cuda and store.type == "cpu"
            old = past.pop(0) if full else torch.empty(part.shape, dtype=part.dtype, device=store, pin_memory=pin)
            past.append(old.copy_(part, non_blocking=True))
        return self.update(x, join_windows(attended, *shape), rest, (self.prompt_keys, self.prompt_values))


class ChannelScale(nn.Module):
    """Brings the channels of every token to a mean square of one, then scales each channel."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=1) * x.shape[1] ** 0.5 * self.weight


class FrameEncoder(nn.Module):
    """Turns every four enlarged frames into one token per 16 x 16 pixels, with a memory of the frames before."""

    def __init__(self, dim: int, dims: tuple[int, int] = (2048, 3072)):
        super().__init__()
        self.conv1 = nn.Conv3d(3 * 16 * 16, dims[0], kernel_size=(4, 3, 3), stride=(2, 1, 1))
        self.norm1 = ChannelScale(dims[0])
        self.conv2 = nn.Conv3d(dims[0], dims[1], kernel_size=(4, 3, 3), stride=(2, 1, 1))
        self.norm2 = ChannelScale(dims[1])
        self.output = nn.Linear(dims[1], dim)

    def forward(self, frames: torch.Tensor, cache: TemporalCache) -> torch.Tensor:
        """[1, 3, 4, H, W] in [-1, 1] to [1, H / 16 * W / 16, dim]."""
        x = pixel_unshuffle(frames, 16)
        for conv, norm in ((self.conv1, self.norm1), (self.conv2, self.norm2)):
            x = F.silu(norm(conv(F.pad(cache.extend(x, keep=2), (1, 1, 1, 1, 0, 0), mode="replicate"))))
        cache.end_chunk()
        return self.output(x.flatten(2).transpose(1, 2))


class RefinerTransformer(nn.Module):
    """One denoising step at the size of the output, on tokens of 16 x 16 x 4 pixels, and the readout of its tokens."""

    def __init__(
        self,
        dim: int = 1536,
        ffn_dim: int = 8960,
        num_heads: int = 12,
        num_layers: int = 30,
        latent_dim: int = 16,
        prompt_tokens: int = 512,
        eps: float = 1e-6,
        grid: tuple[int, int] = (136, 240),
        encoder_dims: tuple[int, int] = (2048, 3072),
        readout: dict | None = None,
    ):
        super().__init__()
        self.latent_dim, self.grid = latent_dim, tuple(grid)
        self.rotary = RotaryEmbedding(dim // num_heads, *self.grid)
        self.frame_encoder = FrameEncoder(dim, tuple(encoder_dims))
        self.patch_embedding = nn.Conv3d(latent_dim, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.blocks = nn.ModuleList(
            [RefinerBlock(dim, ffn_dim, num_heads, eps, prompt_tokens) for _ in range(num_layers)]
        )
        self.readout = PixelReadout(dim, side=4, **(readout or {}))

    def forward(self, noise: torch.Tensor, condition: torch.Tensor, start: int, history: list[list[torch.Tensor]],
                store: torch.device) -> torch.Tensor:
        """The last hidden states of the latent frames from `start` on, [1, frames, height, width, dim].

        `noise` is [1, latent_dim, frames, 2 * height, 2 * width] and `condition` holds the tokens of `frame_encoder`.
        `history` has one list per block, all empty at the start of a clip. It is kept on the device `store`.
        """
        (height, width), frames = self.grid, noise.shape[2]
        near = nearby(height // SIDE, width // SIDE, noise.device)
        pairs = int(len(near) ** 2 * (BUDGET / (16 * height * 16 * width)))
        table = self.rotary(torch.arange(start, start + frames, device=noise.device), start + frames)
        x = self.patch_embedding(noise).flatten(2).transpose(1, 2) + condition
        for block, past in zip(self.blocks, history, strict=True):
            x = block(x, table, (frames, height, width), near, pairs, past, store)
        return x.view(1, frames, height, width, -1)
