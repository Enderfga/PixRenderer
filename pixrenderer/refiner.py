# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Takes a finished clip to 3840 x 2112."""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from .models.encoders import TemporalCache
from .models.refiner import RefinerTransformer
from .pipeline import WEIGHTS, PixRenderer, _download, _load
from .video import HEIGHT, WIDTH

SCALE = 3


class Refiner:
    """Enlarges a finished clip three times and draws the fine detail.

        refiner = Refiner.from_pretrained()
        for frames in refiner(clip):  # uint8 [N, 704, 1280, 3] in, uint8 [n, 2112, 3840, 3] out
            video.write(frames)

    It is a network of its own and needs nothing of `PixRenderer`. The transformer is that of FlashVSR-v1.1, which takes
    one step, and a readout like the one of the renderer turns its hidden states into pixels.
    """

    def __init__(self, model: RefinerTransformer, offload: bool | None = None):
        self.model = model
        if offload is None:  # the history of a clip takes 36 GB, and all the rest 12
            offload = self.device.type == "cuda" and torch.cuda.mem_get_info(self.device)[0] < 52 * 2**30
        self.offload = offload

    @property
    def device(self) -> torch.device:
        return self.model.patch_embedding.weight.device

    @property
    def store(self) -> torch.device:
        """Where the history of a clip is kept."""
        return torch.device("cpu") if self.offload else self.device

    @classmethod
    def from_pretrained(
        cls, weights: str = WEIGHTS, device: str | torch.device = "cuda", offload: bool | None = None
    ) -> Refiner:
        """Load the refiner from the Hugging Face Hub or from a local folder.

        With `offload`, the history of a clip, 36 GB, stays in main memory. The refiner then fits a GPU with 24 GB and
        takes longer. This is the default when less than 52 GB are free on the GPU.
        """
        folder = _download(weights, ["refiner/*", "config.json"])
        with torch.device("meta"):
            model = RefinerTransformer(**json.loads((folder / "config.json").read_text())["refiner"])
        _load(model, folder / "refiner", "refiner")
        model.to(device).eval().requires_grad_(False)
        model.readout.to(memory_format=torch.channels_last)
        return cls(model, offload)

    def _enlarge(self, frames: np.ndarray, start: int, stop: int) -> torch.Tensor:
        """Frames start to stop of the clip, three times as large and with a border, as [1, 3, N, H, W] in [-1, 1].

        Beyond the end of the clip, the last frame is repeated.
        """
        part = frames[np.arange(start, stop).clip(max=len(frames) - 1)]
        x = torch.from_numpy(part).to(self.device).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, scale_factor=SCALE, mode="bicubic", antialias=True).round().clamp(0, 255)
        border = (16 * self.model.grid[0] - x.shape[2]) // 2  # the windows need a height that divides by 128
        x = F.pad(x / 127.5 - 1, (0, 0, border, border), mode="reflect")
        return x.to(self.model.patch_embedding.weight.dtype).transpose(0, 1)[None]

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray, seed: int = 0) -> Iterator[np.ndarray]:
        """Enlarge a clip of uint8 RGB frames. The first part has up to 21 frames and all later ones up to 8."""
        if frames.shape[1:] != (HEIGHT, WIDTH, 3) or frames.dtype != np.uint8 or not len(frames):
            raise ValueError(f"expected uint8 RGB frames of {HEIGHT} x {WIDTH}, got {frames.dtype} {frames.shape}")
        model, total = self.model, len(frames)
        height, width = model.grid
        latents = 6 + 2 * ((max(0, total - 21) + 7) // 8)  # 21 frames, then 8 more for every two latent frames
        noise = torch.randn(
            (1, model.latent_dim, latents, 2 * height, 2 * width), device=self.device,
            generator=torch.Generator(self.device).manual_seed(seed), dtype=model.patch_embedding.weight.dtype,
        ).to(self.store)
        cache, history, state = TemporalCache(), [[] for _ in model.blocks], None
        model.frame_encoder(self._enlarge(frames, 0, 1).expand(-1, -1, 4, -1, -1), cache)  # it looks back from frame 1
        border = (16 * height - SCALE * HEIGHT) // 2
        start = done = 0
        while start < latents:
            stop = start + (6 if start == 0 else 2)
            condition = [
                model.frame_encoder(self._enlarge(frames, 4 * i + 1, 4 * i + 5), cache) for i in range(start, stop)
            ]
            hidden = model(
                noise[:, :, start:stop].to(self.device), torch.cat(condition, dim=1), start, history, self.store
            )
            parts = []
            for item in hidden.split(1, dim=1):
                video, state = model.readout.decode(item, state)
                parts.append(PixRenderer.to_uint8(video[:, :, border : border + SCALE * HEIGHT]))
            part = torch.cat(parts)[: total - done]
            start, done = stop, done + len(part)
            yield part.cpu().numpy()
