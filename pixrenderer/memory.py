# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The keys and values a renderer keeps, and which of them each segment reads."""

from __future__ import annotations

import math

import torch

from .models.layers import RotaryEmbedding


def _join(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort ranges and merge the ones that touch."""
    joined: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if joined and joined[-1][1] == start:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


class StreamMemory:
    """The memory of one stream. It has a fixed size, however long the stream runs.

    Every layer has one buffer, laid out in latent frames:

        | reference | block 0 | slot 0 | ... | slot n |

    A block is `block_frames` latent frames. It reads the reference, block 0, the `recent_frames` latent frames before
    it and itself. Block 0 stays for the whole stream. Later frames take turns in the slots, which have room for just
    those recent frames and the current block, so the video tokens of a full block read one stretch of the buffer
    without a copy. The clean tokens of a block have to be written before the next block starts.

    A slot is as long as the largest number of frames that divides both `block_frames` and `recent_frames`. It holds the
    structure tokens of its frames, then their video tokens: the noisy ones while a block is rendered, the clean ones
    afterwards. Block 0 is laid out in the same way.

    The reference and block 0 are read for the whole stream, from further and further away. Beyond `max_distance`
    latent frames their keys are rotated along with the stream, which holds the distance at a value seen in training.
    A clip that is known to be short needs no such limit, and gets None.
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        frame_tokens: int,
        rotary: RotaryEmbedding,
        *,
        block_frames: int = 3,
        recent_frames: int = 9,
        max_distance: int | None = 38,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ):
        self.frame_tokens, self.rotary = frame_tokens, rotary
        self.block_frames, self.recent_frames, self.max_distance = block_frames, recent_frames, max_distance
        self.slot_frames = math.gcd(block_frames, recent_frames)
        self.ring = recent_frames + block_frames  # latent frames in all slots together
        size = (1, num_heads, (1 + 2 * block_frames + 2 * self.ring) * frame_tokens, head_dim)
        self.keys = [torch.empty(size, dtype=dtype, device=device) for _ in range(num_layers)]
        self.values = [torch.empty(size, dtype=dtype, device=device) for _ in range(num_layers)]
        self.offset = 0  # how far the keys of the reference and block 0 are rotated
        kept = (1, num_heads, (1 + 2 * block_frames) * frame_tokens, head_dim)
        layers = 0 if max_distance is None else num_layers
        self.originals = [torch.empty(kept, dtype=dtype, device=device) for _ in range(layers)]
        self.write: list[tuple[int, int]] = []
        self.read: list[tuple[int, int]] = []

    def _places(self, start: int, end: int, video: bool) -> list[tuple[int, int]]:
        """Where the structure or the video tokens of latent frames [start, end) are kept. `start` begins a slot."""
        n, places = self.slot_frames, []
        for frame in range(start, end, n):
            kept = frame if frame < self.block_frames else self.block_frames + (frame - self.block_frames) % self.ring
            at = 1 + 2 * kept + n * video
            places.append((at, at + min(n, end - frame)))
        return places

    # Each of the next three methods opens the memory for one segment.

    def reference(self) -> StreamMemory:
        self.write = self.read = [(0, 1)]
        return self

    def structure(self, block: int, frames: int) -> StreamMemory:
        self._follow(block)
        first = block * self.block_frames
        self.write = self._places(first, first + frames, video=False)
        self.read = _join([(0, 1), *self.write])
        return self

    def video(self, block: int, frames: int) -> StreamMemory:
        """The noisy tokens of a denoising step or the clean tokens of a finished block."""
        n, first = self.block_frames, block * self.block_frames
        self.write = self._places(first, first + frames, video=True)
        ranges = [(0, 1), *self._places(first, first + frames, video=False), *self.write]
        for start, end in ((0, min(n, first)), (max(n, first - self.recent_frames), first)):  # block 0, recent frames
            ranges += self._places(start, end, video=False) + self._places(start, end, video=True)
        self.read = _join(ranges)
        return self

    def attend(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.frame_tokens
        keys, values, done = self.keys[layer], self.values[layer], 0
        for a, b in self.write:
            own, part = slice(a * s, b * s), slice(done, done + (b - a) * s)
            keys[:, :, own].copy_(key[:, :, part])
            values[:, :, own].copy_(value[:, :, part])
            done = part.stop
        parts = [slice(a * s, b * s) for a, b in self.read]
        if len(parts) == 1:
            return keys[:, :, parts[0]], values[:, :, parts[0]]
        # structure passes and a short last block can have gaps
        return torch.cat([keys[:, :, p] for p in parts], dim=2), torch.cat([values[:, :, p] for p in parts], dim=2)

    def _follow(self, block: int) -> None:
        """Rotate the keys of the reference and block 0 so that the current block is at most max_distance away."""
        offset = 0 if self.max_distance is None else max(0, block * self.block_frames - self.max_distance)
        if offset == self.offset:
            return
        end = (1 + 2 * self.block_frames) * self.frame_tokens
        if self.offset == 0:
            for keys, original in zip(self.keys, self.originals, strict=True):
                original.copy_(keys[:, :, :end])
        turn = self.rotary.time(offset + 1, self.keys[0].device)[offset]
        n = 2 * len(turn)
        for keys, original in zip(self.keys, self.originals, strict=True):
            pairs = torch.view_as_complex(original[..., :n].double().unflatten(-1, (-1, 2)).contiguous())
            keys[:, :, :end, :n] = torch.view_as_real(pairs * turn).flatten(-2).to(keys.dtype)
        self.offset = offset


class ClipMemory:
    """The memory of a clip that is rendered in one piece: all its frames read each other."""

    def __init__(self, num_layers: int):
        self.prefix: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(num_layers)]
        self.keep = False

    def condition(self) -> ClipMemory:
        """The reference, then the structure. Both stay for all denoising steps."""
        self.keep = True
        return self

    def video(self) -> ClipMemory:
        self.keep = False
        return self

    def attend(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [*self.prefix[layer], (key, value)]
        if self.keep:
            self.prefix[layer].append((key, value))
        if len(pairs) == 1:
            return key, value
        return torch.cat([k for k, _ in pairs], dim=2), torch.cat([v for _, v in pairs], dim=2)
