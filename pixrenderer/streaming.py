# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Block-by-block rendering of a structure video that may still be arriving."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import torch

from .memory import StreamMemory
from .models.encoders import TemporalCache
from .models.transformer import FIRST_FRAME, NO_STRUCTURE, REFERENCE_POSITION, STRUCTURE, VIDEO, VIDEO_POSITION
from .schedule import interval_times

if TYPE_CHECKING:
    from .pipeline import PixRenderer


def structure_relaxation(strength: float) -> float:
    """How much noise is mixed into the structure latents, for an adherence strength between 0 and 1."""
    if strength <= 0.0:  # the structure is left out altogether
        return 0.0
    return float((1.0 - torch.tensor(float(strength), dtype=torch.float32)).clamp(0.0, 0.85))


class Stream:
    """One video being rendered. Create it with `PixRenderer.stream`.

    A block is three latent frames: nine video frames at the start of the stream and twelve afterwards. For each block,
    `render` encodes the structure frames once, denoises the block and reads its frames out of the last hidden states.
    """

    def __init__(
        self,
        renderer: PixRenderer,
        *,
        text: torch.Tensor,
        reference: torch.Tensor | None,
        reference_role: int,
        strength: float,
        seed: int,
        num_frames: int | None,
        steps: tuple[int, int],
        recent_frames: int,
    ):
        self.renderer, self.model = renderer, renderer.transformer
        self.block_frames = renderer.config["block_frames"]
        # the sampling times of the first block and of all later ones
        self.times = [interval_times(n, renderer.config["shift"], renderer.config["last_step"]) for n in steps]
        self.anchor = reference if reference_role == FIRST_FRAME else None  # the first video frame, already known
        self.block = 0  # blocks rendered so far
        self.latents = 0  # latent frames rendered so far
        self.ended = False  # a short block is always the last one
        self.structure_cache = TemporalCache()
        self.readout_state: torch.Tensor | None = None
        self.unsaved: tuple[int, int, torch.Tensor] | None = None  # the last block, not yet written to memory

        model = self.model
        self.device = model.device
        latents = None if num_frames is None else (num_frames + 2) // 4 + 1  # filled up to 4n + 1 frames
        # Clips no longer than the training clips need no limit on how far away the first frames may be.
        short = latents is not None and latents <= renderer.config["window_latents"]
        self.memory = StreamMemory(
            len(model.blocks), model.num_heads, model.dim // model.num_heads, model.frame_tokens, model.rotary,
            block_frames=self.block_frames, recent_frames=recent_frames,
            max_distance=None if short else renderer.config["max_distance"], dtype=model.dtype, device=self.device,
        )
        self.text = model.embed_text(text)

        # Relaxing the structure mixes its latents with noise. The model is told how much through the time embedding.
        self.use_structure = strength > 0.0
        self.relax = structure_relaxation(strength)

        self.generator = torch.Generator(self.device).manual_seed(seed)
        self.noise = self.structure_noise = None
        if latents is not None:  # draw all noise at once, so a clip depends on its seed and length alone
            self.noise = self._randn(latents)
            self.structure_noise = self._randn(latents) if self.relax else None

        latent = model.no_reference if reference is None else reference
        modulation, _ = model.embed_time(torch.zeros(1, 1, device=self.device))
        position = torch.tensor([REFERENCE_POSITION], device=self.device)
        tokens = model.patchify(latent, reference_role)
        model(tokens, modulation, position, self.text, self.memory.reference(), keys_only=True)

    def _randn(self, frames: int) -> torch.Tensor:
        size = (1, self.model.latent_dim, frames, *self.model.latent_size)
        return torch.randn(size, generator=self.generator, device=self.device, dtype=torch.float32)

    def _draw(self, tape: torch.Tensor | None, frames: int) -> torch.Tensor:
        return self._randn(frames) if tape is None else tape[:, :, self.latents : self.latents + frames]

    def _check(self, frames: int) -> None:
        if self.ended:
            raise ValueError("a short block has ended this stream, open a new one to go on")
        if not 0 < frames <= self.next_frames or (self.next_frames - frames) % 4:
            raise ValueError(
                f"this block takes {self.next_frames} structure frames, or 4 or 8 fewer to end the video. Got {frames}"
            )
        if self.noise is not None and self.latents + (frames + 3) // 4 > self.noise.shape[2]:
            raise ValueError("this block goes beyond the num_frames that the stream was opened with")

    @property
    def next_frames(self) -> int:
        """How many structure frames the next block takes."""
        return 4 * self.block_frames - (3 if self.block == 0 else 0)

    def _positions(self, first: int, frames: int) -> torch.Tensor:
        return torch.arange(first, first + frames, device=self.device) + VIDEO_POSITION

    def _times(self, value: float, frames: int) -> torch.Tensor:
        """One model time per latent frame. A given first frame is clean, so its time is always zero."""
        time = torch.full((1, frames), value * 1000, dtype=torch.float32, device=self.device)
        if self.anchor is not None and self.block == 0:
            time[:, 0] = 0.0
        return time

    def _pin(self, latent: torch.Tensor) -> torch.Tensor:
        """Put the given first frame into the first block."""
        if self.anchor is None or self.block > 0:
            return latent
        return torch.cat([self.anchor.to(latent.dtype), latent[:, :, 1:]], dim=2)

    def _read_structure(self, frames: torch.Tensor) -> int:
        """Encode the structure frames of the block and write their keys and values to memory."""
        n = (len(frames) + 3) // 4
        if self.use_structure:
            pixels = self.renderer.to_pixels(frames).permute(3, 0, 1, 2)[None]
            latent = self.renderer.structure_encoder(pixels, self.structure_cache)
            if self.relax:
                noise = self._draw(self.structure_noise, n)
                latent = (1.0 - self.relax) * latent.float() + self.relax * noise
            role = STRUCTURE
        else:
            latent, role = self.model.no_structure.expand(-1, -1, n, -1, -1), NO_STRUCTURE
        time = torch.full((1, n), self.relax * 1000, dtype=torch.float32, device=self.device)
        modulation, _ = self.model.embed_time(time)
        tokens, positions = self.model.patchify(latent, role), self._positions(self.latents, n)
        self.model(tokens, modulation, positions, self.text, self.memory.structure(self.block, n), keys_only=True)
        return n

    @torch.inference_mode()
    def save(self) -> None:
        """Write the last rendered block to memory, for the blocks after it.

        `render` does this when it starts the next block. Call it earlier, while the frames are already on screen, to
        make the next block respond sooner.
        """
        if self.unsaved is None:
            return
        block, first, latent = self.unsaved
        self.unsaved = None
        n = latent.shape[2]
        modulation, _ = self.model.embed_time(torch.zeros(1, n, device=self.device))
        tokens, positions = self.model.patchify(latent, VIDEO), self._positions(first, n)
        self.model(tokens, modulation, positions, self.text, self.memory.video(block, n), keys_only=True)

    @torch.inference_mode()
    def render(self, structure: torch.Tensor, as_uint8: bool = True) -> torch.Tensor:
        """Render the next block.

        `structure` holds `next_frames` uint8 RGB frames, [N, 704, 1280, 3]. Only the last block of a video may be
        shorter, by a multiple of four frames, and it ends the stream. Returns as many rendered frames in the same
        format, or as [N, 3, 704, 1280] in [-1, 1] without `as_uint8`.
        """
        self._check(len(structure))
        self.save()
        n = self._read_structure(structure)
        x = self._draw(self.noise, n)
        positions = self._positions(self.latents, n)
        for start, end in pairwise(self.times[min(self.block, 1)]):
            x = self._pin(x)
            time = self._times(start, n)
            modulation, embedding = self.model.embed_time(time)
            memory = self.memory.video(self.block, n)
            hidden = self.model(self.model.patchify(x, VIDEO), modulation, positions, self.text, memory)
            x = x + (end - start) * self.model.velocity(hidden, embedding, time, self._times(end, n))
        x = self._pin(x).to(self.model.dtype)

        tokens = hidden.view(1, n, *self.model.grid, self.model.dim)
        frames, self.readout_state = self.renderer.readout.decode(tokens, self.readout_state)
        self.unsaved = (self.block, self.latents, x)
        self.ended = len(structure) < self.next_frames
        self.block, self.latents = self.block + 1, self.latents + n
        return self.renderer.to_uint8(frames) if as_uint8 else frames.clamp(-1, 1)
