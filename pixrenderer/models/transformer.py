# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The reference renderer: Wan2.2-TI2V-5B with reference, structure and video tokens in one self-attention.

Tokens come in segments, and a segment is a run of latent frames with one role:

    reference   one frame that carries the appearance. It only reads itself.
    structure   the structure video. It reads the reference and the structure frames of its own chunk.
    video       the frames being rendered. They read the reference, the structure and the video.

Reference and structure tokens never read video tokens, so their keys and values do not change during denoising. The
model therefore computes them once and keeps them, and a denoising step only runs the video tokens.
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interval_head import Head
from .layers import Block, RotaryEmbedding, sinusoidal_embedding

# Token roles, each with a learned embedding.
FIRST_FRAME, STRUCTURE, VIDEO, NO_REFERENCE, NO_STRUCTURE, REFERENCE_IMAGE = range(6)

# Time positions. The reference sits at 0 and the first video frame at 16.
REFERENCE_POSITION, VIDEO_POSITION = 0, 16


class Memory(Protocol):
    """Decides what the tokens of a segment read. Implementations are in `pixrenderer.memory`."""

    def attend(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store what later segments need of these keys and values, and return everything this segment reads."""


class RendererTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 3072,
        ffn_dim: int = 14336,
        num_heads: int = 24,
        num_layers: int = 30,
        latent_dim: int = 48,
        text_dim: int = 4096,
        text_tokens: int = 512,
        time_dim: int = 256,
        eps: float = 1e-6,
        latent_size: tuple[int, int] = (44, 80),
        num_basis: int = 128,
        shift: float = 5.0,
    ):
        super().__init__()
        self.dim, self.num_heads = dim, num_heads
        self.latent_dim, self.text_tokens, self.time_dim = latent_dim, text_tokens, time_dim
        self.latent_size = tuple(latent_size)
        self.grid = (latent_size[0] // 2, latent_size[1] // 2)
        self.frame_tokens = self.grid[0] * self.grid[1]

        self.patch_embedding = nn.Conv3d(latent_dim, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(time_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.role_embedding = nn.Embedding(6, dim)
        self.no_reference = nn.Parameter(torch.zeros(1, latent_dim, 1, *latent_size))
        self.no_structure = nn.Parameter(torch.zeros(1, latent_dim, 1, *latent_size))
        self.blocks = nn.ModuleList([Block(dim, ffn_dim, num_heads, eps) for _ in range(num_layers)])
        self.head = Head(dim, latent_dim * 4, eps, num_basis, shift)
        self.rotary = RotaryEmbedding(dim // num_heads, *self.grid)

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embedding.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embedding.weight.device

    # Inputs and outputs

    def patchify(self, latent: torch.Tensor, role: int) -> torch.Tensor:
        """Latent frames [B, 48, F, H, W] to tokens [B, F * frame_tokens, dim]."""
        x = self.patch_embedding(latent.to(self.dtype)).flatten(2).transpose(1, 2).contiguous()
        return x + self.role_embedding.weight[role]

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """Head outputs [B, F, frame_tokens, 192] to a latent [B, 48, F, H, W]."""
        b, f = x.shape[:2]
        x = x.reshape(b, f, *self.grid, 2, 2, self.latent_dim)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(b, self.latent_dim, f, *self.latent_size)

    def embed_time(self, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Model times in [0, 1000], one per frame [B, F], to the block modulation and the head embedding."""
        x = sinusoidal_embedding(self.time_dim, time.flatten()).to(self.dtype)
        x = self.time_embedding(x)
        return self.time_projection(x).view(*time.shape, 6, self.dim), x.view(*time.shape, self.dim)

    def embed_text(self, text: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Text embeddings [tokens, 4096] to the cross-attention keys and values of every block."""
        text = text.to(self.device, self.dtype)
        x = self.text_embedding(F.pad(text, (0, 0, 0, self.text_tokens - len(text)))[None])
        return [block.cross_attn.keys_values(x) for block in self.blocks]

    # Transformer

    def forward(
        self,
        tokens: torch.Tensor,
        modulation: torch.Tensor,
        positions: torch.Tensor,
        text: list[tuple[torch.Tensor, torch.Tensor]],
        memory: Memory,
        *,
        keys_only: bool = False,
    ) -> torch.Tensor | None:
        """Run one segment through all blocks and return its hidden states.

        `positions` are the time positions of the segment's frames. With `keys_only` the segment is run for the keys and
        values it leaves in `memory`, and the pass ends as soon as the last block has made them.
        """
        table = self.rotary(positions, int(positions[-1]) + 1)
        for layer, block in enumerate(self.blocks):
            query, key, value, rest = block.project(tokens, modulation, table)
            keys, values = memory.attend(layer, key, value)
            if keys_only and layer == len(self.blocks) - 1:
                return None
            tokens = block.update(tokens, F.scaled_dot_product_attention(query, keys, values), rest, text[layer])
        return tokens

    def velocity(
        self, hidden: torch.Tensor, embedding: torch.Tensor, start: torch.Tensor, end: torch.Tensor
    ) -> torch.Tensor:
        """The mean velocity from time `start` to time `end`, both [B, F], as a latent in float32."""
        return self.unpatchify(self.head(hidden, embedding, start, end)).float()
