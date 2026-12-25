# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Wan2.2 (https://github.com/Wan-Video/Wan2.2, wan/modules/model.py).
# Changes: a block is split into the part that makes queries, keys and values and the part that uses the attention
# output, so the caller decides which cached tokens a query reads; the time modulation is stored once per frame; the
# rotary table is indexed by explicit frame positions; attention runs on PyTorch's scaled_dot_product_attention.
"""Building blocks of the Wan2.2-TI2V-5B transformer, with parameter names unchanged."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Sinusoidal embedding of a flat list of positions, in float64."""
    half = dim // 2
    position = position.to(torch.float64)
    angle = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    return torch.cat([torch.cos(angle), torch.sin(angle)], dim=1)


def rotary_table(length: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Complex rotations of one axis, [length, dim / 2]."""
    step = 1.0 / torch.pow(theta, torch.arange(0, dim, 2, device="cpu").to(torch.float64).div(dim))
    angle = torch.outer(torch.arange(length, device="cpu"), step)
    return torch.polar(torch.ones_like(angle), angle)


class RotaryEmbedding:
    """Rotary positions of video tokens: a time, a height and a width part, as in Wan2.2.

    The time position of every frame is given explicitly, because tokens of different roles share positions: a
    structure frame and the video frame it describes sit at the same place.
    """

    def __init__(self, head_dim: int, height: int, width: int):
        self.space_dim = 2 * (head_dim // 6)
        self.time_dim = head_dim - 2 * self.space_dim
        self.height, self.width = height, width
        self._time: torch.Tensor | None = None
        self._space: torch.Tensor | None = None

    def time(self, end: int, device: torch.device) -> torch.Tensor:
        """The time rotations of positions 0 .. end - 1 at least. The table grows with the stream."""
        if self._time is None or end > len(self._time) or self._time.device != device:
            length = 1024 if self._time is None else len(self._time)
            while length < end:
                length *= 2
            self._time = rotary_table(length, self.time_dim).to(device)
        return self._time

    def space(self, device: torch.device) -> torch.Tensor:
        """The height and width rotations of the tokens of one frame."""
        if self._space is None or self._space.device != device:
            h, w = self.height, self.width
            axis = rotary_table(max(h, w), self.space_dim)
            rows, columns = axis[:h, None].expand(h, w, -1), axis[None, :w].expand(h, w, -1)
            self._space = torch.cat([rows, columns], dim=-1).reshape(h * w, -1).to(device)
        return self._space

    def __call__(self, frames: torch.Tensor, end: int) -> torch.Tensor:
        """Rotations of all tokens of the given frame positions (all below end), [1, tokens, 1, head_dim / 2]."""
        time, space = self.time(end, frames.device)[frames], self.space(frames.device)
        n, s = len(time), len(space)
        table = torch.cat([time[:, None].expand(n, s, -1), space[None].expand(n, s, -1)], dim=-1)
        return table.reshape(1, n * s, 1, -1)


def in_parts(function, *inputs: torch.Tensor, size: int = 8192) -> torch.Tensor:
    """Apply a function to the tokens (dimension 1) in parts. This bounds the memory of long offline sequences."""
    if inputs[0].shape[1] <= size:
        return function(*inputs)
    return torch.cat([function(*part) for part in zip(*[x.split(size, dim=1) for x in inputs], strict=True)], dim=1)


def _rotate(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    pairs = torch.view_as_complex(x.to(torch.float64).unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * table).flatten(-2).type_as(x)


def rotate(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Apply rotary positions to [batch, tokens, heads, head_dim]."""
    return in_parts(_rotate, x, table)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class LayerNorm(nn.LayerNorm):
    """LayerNorm computed in float32 whatever the dtype of its input and weights."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = None if self.weight is None else self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).type_as(x)


class Attention(nn.Module):
    """Projections of one multi-head attention layer. Tensors with heads are [batch, heads, tokens, head_dim]."""

    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps)
        self.norm_k = RMSNorm(dim, eps)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, -1))

    def queries(self, x: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        q = self._heads(self.norm_q(self.q(x)))
        return (q if table is None else rotate(q, table)).transpose(1, 2)

    def keys_values(self, x: torch.Tensor, table: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        k = self._heads(self.norm_k(self.k(x)))
        v = self._heads(self.v(x))
        return (k if table is None else rotate(k, table)).transpose(1, 2), v.transpose(1, 2)

    def output(self, x: torch.Tensor) -> torch.Tensor:
        return self.o(x.transpose(1, 2).flatten(2))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Shift and scale the tokens of every frame. x [batch, tokens, dim], shift and scale [batch, frames, dim]."""
    y = x.view(len(x), shift.shape[1], -1, x.shape[-1])
    return (y * (1 + scale[:, :, None]) + shift[:, :, None]).view_as(x)


def gated(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Scale the tokens of every frame by its gate, [batch, frames, dim]."""
    return (x.view(len(x), gate.shape[1], -1, x.shape[-1]) * gate[:, :, None]).view_as(x)


class Block(nn.Module):
    """One transformer block, in two halves with the self-attention between them."""

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float):
        super().__init__()
        self.norm1 = LayerNorm(dim, eps, elementwise_affine=False)
        self.self_attn = Attention(dim, num_heads, eps)
        self.norm3 = LayerNorm(dim, eps, elementwise_affine=True)
        self.cross_attn = Attention(dim, num_heads, eps)
        self.norm2 = LayerNorm(dim, eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def project(self, x: torch.Tensor, time: torch.Tensor, table: torch.Tensor):
        """Queries, keys and values of the tokens x, and what the second half needs of the time.

        `time` holds six modulation vectors for every frame, [batch, frames, 6, dim].
        """
        shift, scale, gate, *rest = (self.modulation[:, None] + time).unbind(2)
        y = modulate(self.norm1(x), shift, scale)
        return self.self_attn.queries(y, table), *self.self_attn.keys_values(y, table), (gate, *rest)

    def update(self, x: torch.Tensor, attended: torch.Tensor, time, text: tuple[torch.Tensor, torch.Tensor]):
        """The tokens after self-attention, cross-attention to the text and the feed-forward layer."""
        gate, ffn_shift, ffn_scale, ffn_gate = time
        x = x + gated(self.self_attn.output(attended), gate)
        query = self.cross_attn.queries(self.norm3(x))
        x = x + self.cross_attn.output(F.scaled_dot_product_attention(query, *text))
        return x + gated(in_parts(self.ffn, modulate(self.norm2(x), ffn_shift, ffn_scale)), ffn_gate)

    def forward(self, x: torch.Tensor, time: torch.Tensor, table: torch.Tensor, text: torch.Tensor, attend):
        """The whole block in one call, for training, where all tokens are known at once.

        `attend` turns queries, keys and values into the attention output. `text` holds the embedded prompt tokens.
        """
        query, key, value, rest = self.project(x, time, table)
        return self.update(x, attend(query, key, value), rest, self.cross_attn.keys_values(text))
