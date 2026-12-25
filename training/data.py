# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Training samples, and how a sample becomes a condition.

Samples are tar files written by `tools/encode_samples.py`, in folders `<root>/<frames>/<kind>/`. The kind says what the
structure video is made of:

    dense     whole surfaces, such as grey boxes, semantic maps or depth
    sparse    a few marks on black, such as skeletons and boxes
    none      no structure video, the clip is learned from its first frame and the prompt alone
"""

from __future__ import annotations

import io
import json
import math
import random
import tarfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load as load_tensors
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from pixrenderer.models.encoders import AppearanceEncoder

from .model import Condition

KINDS = ("dense", "sparse", "none")


# Reading


def _image(data: bytes) -> torch.Tensor:
    import cv2

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()


def _video(data: bytes, frames: int) -> torch.Tensor:
    import av

    with av.open(io.BytesIO(data)) as file:
        images = [f.to_ndarray(format="rgb24") for f in file.decode(video=0)][:frames]
    if len(images) != frames:
        raise ValueError(f"expected {frames} structure frames, got {len(images)}")
    return torch.from_numpy(np.stack(images)).permute(3, 0, 1, 2).contiguous()


def decode(files: dict[str, bytes], frames: int, kind: str) -> dict:
    """One sample: tensors as they are stored, images and videos as uint8."""
    sample = {**load_tensors(files["tensors"]), **json.loads(files["json"]), "frames": frames, "kind": kind}
    sample["first"] = _image(files["first.jpg"])
    sample["far"] = _image(files["far.jpg"])
    strip = _image(files["align.jpg"])  # frames for the alignment loss, stacked from top to bottom
    sample["align"] = strip.unflatten(1, (-1, 480)).transpose(0, 1)
    if kind != "none":
        sample["structure"] = _video(files["structure.mp4"], frames)
    return sample


class Samples(IterableDataset):
    """Endless samples of one length, with the three kinds mixed at the given shares."""

    def __init__(self, root: str | Path, frames: int, shares: dict[str, float], seed: int, rank: int, world: int):
        self.frames, self.seed, self.rank, self.world = frames, seed, rank, world
        self.shares = {k: v for k, v in shares.items() if v > 0}
        self.files = {k: sorted((Path(root) / str(frames) / k).glob("*.tar")) for k in self.shares}
        for kind, files in self.files.items():
            if not files:
                raise FileNotFoundError(f"no {kind} samples in {Path(root) / str(frames)}")

    def _stream(self, kind: str, worker: int, workers: int) -> Iterator[dict]:
        epoch, lane, lanes = 0, self.rank * workers + worker, self.world * workers
        while True:
            files = list(self.files[kind])
            random.Random(f"{self.seed} {kind} {epoch}").shuffle(files)
            own = files[lane::lanes] or files[lane % len(files) :] + files[: lane % len(files)]
            for path in own:
                with tarfile.open(path) as tar:
                    key, files_of_key = None, {}
                    for member in [*tar, None]:
                        name = None if member is None else member.name.split(".", 1)
                        if key is not None and (name is None or name[0] != key):
                            yield decode(files_of_key, self.frames, kind)
                            files_of_key = {}
                        if name is not None:
                            key = name[0]
                            files_of_key[name[1]] = tar.extractfile(member).read()
            epoch += 1

    def __iter__(self) -> Iterator[dict]:
        info = get_worker_info()
        worker, workers = (0, 1) if info is None else (info.id, info.num_workers)
        draw = random.Random(f"{self.seed} {self.rank} {worker}")
        streams = {k: self._stream(k, worker, workers) for k in self.shares}
        while True:
            yield next(streams[draw.choices(list(self.shares), list(self.shares.values()))[0]])


class Clips:
    """The next training clip. All ranks get the same length at the same time."""

    def __init__(self, config, context, shares: dict[str, float] | None = None):
        self.context, self.lengths = context, config.lengths
        self.streams = {}
        for frames in self.lengths:
            mix, seed = shares or config.shares, config.seed + frames
            data = Samples(config.data, frames, mix, seed, context.rank, context.world)
            loader = DataLoader(
                data, batch_size=None, num_workers=config.workers, pin_memory=True,
                multiprocessing_context="spawn" if config.workers else None,
            )
            self.streams[frames] = iter(loader)

    def next(self) -> dict:
        frames = self.context.shared.choices(list(self.lengths), list(self.lengths.values()))[0]
        return next(self.streams[frames])


# Conditions


def draw_strength(kind: str, draw: random.Random) -> float:
    """Adherence strengths seen in training. About a third of the clips of each kind are followed exactly."""
    if kind == "dense":
        if draw.random() < 0.45:
            return draw.uniform(0.25, 0.85)
        return 1.0 if draw.random() < 0.65 else draw.uniform(0.88, 1.0)
    return 1.0 if draw.random() < 0.35 else draw.uniform(0.35, 0.90)


def coarsen(pixels: torch.Tensor, strength: float, draw: random.Random) -> torch.Tensor:
    """Make a dense structure video rougher, the more so the lower its strength, [1, 3, T, H, W].

    Either the shapes grow, mostly sideways, or the video turns into blocks. The model learns that a loosely followed
    structure gives the layout and the motion but not the outlines.
    """
    amount = min(1.0, (0.68 - strength) / 0.50)
    frames = pixels[0].transpose(0, 1).float()
    h, w = frames.shape[-2:]
    if draw.random() < 0.55:
        kw, kh = 2 * round(3 + 14 * amount) + 1, 2 * round(1 + 5 * amount) + 1
        frames = torch.cat([F.max_pool2d(f, (kh, kw), 1, (kh // 2, kw // 2)) for f in frames.split(16)])
    else:
        block = max(4, round(4 + 16 * amount))
        frames = F.interpolate(F.interpolate(frames, (h // block, w // block), mode="area"), (h, w), mode="nearest")
    return frames.transpose(0, 1)[None].to(pixels.dtype)


def rotate_hue(pixels: torch.Tensor, angle: float) -> torch.Tensor:
    """Turn all colours by an angle in the chroma plane of BT.601. Greys do not change. Pixels are in [-1, 1]."""
    r, g, b = ((pixels.float() + 1) / 2).unbind(1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    c, s = math.cos(angle), math.sin(angle)
    cb, cr = cb * c - cr * s, cb * s + cr * c
    rgb = torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], dim=1)
    return (2 * rgb.clamp(0, 1) - 1).to(pixels.dtype)


def _pixels(image: torch.Tensor, device: torch.device) -> torch.Tensor:
    return image.to(device, torch.bfloat16, non_blocking=True) / 127.5 - 1.0


class Conditions:
    """Turns samples into clean latents and conditions, with the random choices of training."""

    def __init__(self, config, context, appearance: AppearanceEncoder, empty_text: torch.Tensor | None = None):
        self.config, self.draw, self.device = config, context.random, context.device
        self.appearance, self.empty_text = appearance, empty_text

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.appearance(_pixels(image, self.device)[None, :, None])

    @torch.no_grad()
    def __call__(self, sample: dict, *, teacher: bool = False):
        """The clean latents and the condition of a sample. Its structure is still a video, for the structure encoder.

        With `teacher`, also the condition of the stage 4 teacher: the same clip with its aligned first frame and with
        the structure as it is, followed exactly.
        """
        draw, config, device = self.draw, self.config, self.device
        clean = sample["latent"][None].to(device, torch.bfloat16, non_blocking=True)
        text = sample["text"]
        if self.empty_text is not None and draw.random() < config.drop_text:
            text = self.empty_text

        # The look: usually the first frame, otherwise a later frame of the scene or one from outside the clip.
        kind = sample["kind"]
        drop = draw.random() < config.drop_reference or (kind == "none" and draw.random() < config.drop_first_of_none)
        first = kind == "none" or draw.random() < config.first_frame
        reference = None if drop else self.encode(sample["first" if first else "far"])
        condition = Condition(text.to(device, non_blocking=True), reference, first and not drop)

        exact = None
        if kind != "none" and draw.random() >= config.drop_structure:
            pixels = _pixels(sample["structure"], device)[None]
            strength = draw_strength(kind, draw)
            angle = draw.uniform(-math.pi, math.pi) if draw.random() < 0.85 and not sample.get("true_color") else 0.0
            exact = rotate_hue(pixels, angle) if angle else pixels
            if kind == "dense" and strength < 0.68 and draw.random() < 0.70:
                pixels = coarsen(pixels, strength, draw)
                condition.structure = rotate_hue(pixels, angle) if angle else pixels
            else:
                condition.structure = exact
            condition.strength = strength
        if not teacher:
            return clean, condition
        aligned = reference if condition.first else self.encode(sample["first"])
        return clean, condition, replace(condition, reference=aligned, first=True, structure=exact, strength=1.0)
