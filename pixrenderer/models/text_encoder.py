# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Wan2.2 (https://github.com/Wan-Video/Wan2.2, wan/modules/t5.py and tokenizers.py), modified from
# transformers.models.t5.modeling_t5. Changes: only the encoder is kept, with one call from a string to embeddings.
"""The umT5-XXL text encoder that Wan2.2-TI2V-5B ships with."""

from __future__ import annotations

import html
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class T5LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.type_as(self.weight)


class T5Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        q, k, v = (layer(x).unflatten(-1, (self.num_heads, -1)) for layer in (self.q, self.k, self.v))
        bias = x.new_zeros(len(x), self.num_heads, x.shape[1], x.shape[1]) + position
        bias.masked_fill_(mask[:, None, None] == 0, torch.finfo(x.dtype).min)
        weight = torch.einsum("binc,bjnc->bnij", q, k) + bias  # T5 does not scale its attention logits
        weight = F.softmax(weight.float(), dim=-1).type_as(weight)
        return self.o(torch.einsum("bnij,bjnc->binc", weight, v).flatten(2))


class T5FeedForward(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, ffn_dim, bias=False), GELU())
        self.fc1 = nn.Linear(dim, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x) * self.gate(x))


class T5RelativeEmbedding(nn.Module):
    def __init__(self, num_buckets: int, num_heads: int, max_distance: int = 128):
        super().__init__()
        self.num_buckets, self.max_distance = num_buckets, max_distance
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def forward(self, length: int) -> torch.Tensor:
        at = torch.arange(length, device=self.embedding.weight.device)
        relative = at.unsqueeze(0) - at.unsqueeze(1)
        half = self.num_buckets // 2
        bucket = (relative > 0).long() * half
        relative = relative.abs()
        exact = half // 2
        far = torch.log(relative.float() / exact) / math.log(self.max_distance / exact) * (half - exact)
        far = torch.min(exact + far.long(), torch.full_like(relative, half - 1))
        bucket = bucket + torch.where(relative < exact, relative, far)
        return self.embedding(bucket).permute(2, 0, 1).unsqueeze(0).contiguous()


class T5Block(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, num_heads: int, num_buckets: int):
        super().__init__()
        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, num_heads)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, ffn_dim)
        self.pos_embedding = T5RelativeEmbedding(num_buckets, num_heads)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask, self.pos_embedding(x.shape[1]))
        return x + self.ffn(self.norm2(x))


class TextEncoder(nn.Module):
    """umT5-XXL encoder. The layout matches `models_t5_umt5-xxl-enc-bf16.pth` of Wan2.2-TI2V-5B."""

    max_tokens = 512

    def __init__(self, vocab_size: int = 256384, dim: int = 4096, ffn_dim: int = 10240, num_heads: int = 64,
                 num_layers: int = 24, num_buckets: int = 32):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([T5Block(dim, ffn_dim, num_heads, num_buckets) for _ in range(num_layers)])
        self.norm = T5LayerNorm(dim)
        self.tokenizer = None

    @classmethod
    def from_wan(cls, weights: str, tokenizer: str, device: str | torch.device = "cpu") -> TextEncoder:
        """Load the text encoder file and the tokenizer folder of a Wan2.2-TI2V-5B download."""
        from transformers import AutoTokenizer

        with torch.device("meta"):
            model = cls()
        state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        model.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        return model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    @staticmethod
    def clean(text: str) -> str:
        import ftfy

        return re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(text)))).strip()

    @torch.no_grad()
    def forward(self, prompt: str) -> torch.Tensor:
        """The embeddings of one prompt, [tokens, dim]. Prompts are cut at 512 tokens."""
        batch = self.tokenizer(
            [self.clean(prompt)], return_tensors="pt", padding="max_length", truncation=True, max_length=self.max_tokens
        )
        mask = batch.attention_mask.to(self.norm.weight.device)
        x = self.token_embedding(batch.input_ids.to(mask.device))
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)[0, : int(mask.sum())]
