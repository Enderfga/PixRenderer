# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The complete renderer: encoders, transformer and pixel readout."""

from __future__ import annotations

import json
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from .memory import ClipMemory
from .models.encoders import AppearanceEncoder, StructureEncoder
from .models.readout import PixelReadout
from .models.text_encoder import TextEncoder
from .models.transformer import (
    FIRST_FRAME,
    NO_REFERENCE,
    NO_STRUCTURE,
    REFERENCE_IMAGE,
    REFERENCE_POSITION,
    STRUCTURE,
    VIDEO,
    VIDEO_POSITION,
    RendererTransformer,
)
from .schedule import interval_times
from .streaming import Stream, structure_relaxation
from .video import HEIGHT, WIDTH

WEIGHTS = "Enderfga/PixRenderer"
TEXT_ENCODER = "Wan-AI/Wan2.2-TI2V-5B"
TEXT_FILES = ("models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl")
MIN_STRENGTH = 0.25  # the loosest structure seen in training


def _download(name: str, patterns: list[str]) -> Path:
    """A local folder as it is, or the matching files of a Hugging Face repository."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, allow_patterns=patterns))


def _tensor(frames: torch.Tensor | np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(frames)) if isinstance(frames, np.ndarray) else frames


def _full(frames: int) -> int:
    """The model renders 4n + 1 frames, so a clip is filled up to the next such length."""
    return frames + (1 - frames) % 4


def _cut(frames: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Frames start to stop of a clip. Beyond its end, the last one is repeated."""
    part = frames[start:stop]
    missing = stop - start - len(part)
    return torch.cat([part, frames[-1:].expand(missing, -1, -1, -1)]) if missing else part


def _load(model: torch.nn.Module, folder: Path, name: str) -> None:
    from safetensors.torch import load_file

    state = {}
    for file in sorted(folder.glob(f"{name}*.safetensors")):
        state.update(load_file(file))
    model.load_state_dict(state, strict=True, assign=True)


class PixRenderer:
    """Renders a structure video into a finished video.

    The look comes from the prompt and, if one is given, from a first frame or a reference image.

        renderer = PixRenderer.from_pretrained()
        frames = renderer(structure, first_frame=image, prompt="a neon city at night")

    There are two sets of weights. "streaming" renders block by block (see `stream`). "offline" renders a clip in one
    piece, with every frame reading all others.
    """

    def __init__(
        self,
        config: dict,
        transformer: RendererTransformer,
        structure_encoder: StructureEncoder,
        appearance_encoder: AppearanceEncoder,
        readout: PixelReadout,
        text_encoder: TextEncoder | None = None,
    ):
        self.config = config
        self.transformer = transformer
        self.structure_encoder = structure_encoder
        self.appearance_encoder = appearance_encoder
        self.readout = readout
        self.text_encoder = text_encoder
        self.last_text: tuple[str, torch.Tensor] | None = None

    @classmethod
    def from_pretrained(
        cls,
        weights: str = WEIGHTS,
        variant: str = "streaming",
        text_encoder: str | None = TEXT_ENCODER,
        device: str | torch.device = "cuda",
    ) -> PixRenderer:
        """Load the renderer from the Hugging Face Hub or from local folders.

        `weights` is this project's repository and `text_encoder` is Wan2.2-TI2V-5B, of which only the text encoder is
        used. Pass `text_encoder=None` to load without it and give text embeddings instead of prompts.
        """
        folder = _download(weights, [f"{variant}/*", "encoders/*", "config.json"])
        config = json.loads((folder / "config.json").read_text())
        config = {**config["common"], **config[variant]}
        with torch.device("meta"):
            transformer = RendererTransformer(**config["transformer"])
            structure_encoder = StructureEncoder()
            appearance_encoder = AppearanceEncoder()
            readout = PixelReadout(config["transformer"]["dim"])
        _load(transformer, folder / variant, "transformer")
        _load(structure_encoder, folder / variant, "structure_encoder")
        _load(readout, folder / variant, "readout")
        _load(appearance_encoder, folder / "encoders", "appearance_encoder")
        text = None
        if text_encoder is not None:
            files = _download(text_encoder, [TEXT_FILES[0], TEXT_FILES[1] + "/*"])
            text = TextEncoder.from_wan(str(files / TEXT_FILES[0]), str(files / TEXT_FILES[1]))
        for module in (transformer, structure_encoder, appearance_encoder):
            module.to(device, torch.bfloat16).eval().requires_grad_(False)
        readout.to(device, torch.float32, memory_format=torch.channels_last).eval().requires_grad_(False)
        return cls(config, transformer, structure_encoder, appearance_encoder, readout, text)

    @property
    def device(self) -> torch.device:
        return self.transformer.device

    # Inputs

    def to_pixels(self, frames: torch.Tensor | np.ndarray) -> torch.Tensor:
        """uint8 RGB frames to model pixels in [-1, 1]."""
        if frames.shape[-3:] != (HEIGHT, WIDTH, 3) or str(frames.dtype).split(".")[-1] != "uint8":
            raise ValueError(f"expected uint8 RGB frames of {HEIGHT} x {WIDTH}, got {frames.dtype} {(*frames.shape,)}")
        return _tensor(frames).to(self.device, self.transformer.dtype).div_(127.5).sub_(1.0)

    @staticmethod
    def to_uint8(frames: torch.Tensor) -> torch.Tensor:
        """[N, 3, H, W] in [-1, 1] to uint8 RGB frames [N, H, W, 3]."""
        return ((frames.clamp(-1, 1) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1)

    @torch.inference_mode()
    def encode_image(self, image: torch.Tensor | np.ndarray) -> torch.Tensor:
        """The latent frame of an RGB image, uint8 [704, 1280, 3]."""
        return self.appearance_encoder(self.to_pixels(image).permute(2, 0, 1)[None, :, None])

    @torch.inference_mode()
    def encode_prompt(self, prompt: str | torch.Tensor) -> torch.Tensor:
        """Text embeddings of a prompt. Embeddings are passed through, and the last prompt is remembered.

        The text encoder visits the GPU for this call only, which takes a few seconds.
        """
        if not isinstance(prompt, str):
            return prompt
        if self.last_text is not None and self.last_text[0] == prompt:
            return self.last_text[1]
        if self.text_encoder is None:
            raise ValueError("the renderer was loaded without a text encoder")
        self.text_encoder.to(self.device)
        text = self.text_encoder(prompt)
        self.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        self.last_text = (prompt, text)
        return text

    def _reference(self, first_frame, reference_image) -> tuple[torch.Tensor | None, int]:
        if first_frame is not None and reference_image is not None:
            raise ValueError("give a first frame or a reference image, not both")
        if first_frame is not None:
            return self.encode_image(first_frame), FIRST_FRAME
        if reference_image is not None:
            return self.encode_image(reference_image), REFERENCE_IMAGE
        return None, NO_REFERENCE

    # Rendering

    @torch.inference_mode()
    def stream(
        self,
        *,
        prompt: str | torch.Tensor,
        first_frame: torch.Tensor | np.ndarray | None = None,
        reference_image: torch.Tensor | np.ndarray | None = None,
        strength: float = 1.0,
        seed: int = 0,
        num_frames: int | None = None,
        fast: bool = False,
    ) -> Stream:
        """Open a stream. Its `render` method takes the structure video block by block, for as long as it runs.

        first_frame      how the first video frame looks, exactly
        reference_image  what the video should look like, without being one of its frames
        strength         how strictly the video follows the structure, from 0.25 to 1. With 0 it ignores the structure.
        num_frames       length of the video, if it is known. The noise then matches that of `__call__`.
        fast             three steps instead of four after the first block, and a shorter memory
        """
        if self.config["mode"] != "streaming":
            raise ValueError("these weights render whole clips, load variant='streaming' to stream")
        self._check_strength(strength)
        preset = self.config["fast"] if fast else self.config
        reference, role = self._reference(first_frame, reference_image)
        return Stream(
            self, text=self.encode_prompt(prompt), reference=reference, reference_role=role, strength=strength,
            seed=seed, num_frames=num_frames, steps=tuple(preset["num_steps"]), recent_frames=preset["recent_frames"],
        )

    @staticmethod
    def _check_strength(strength: float) -> None:
        if strength != 0.0 and not MIN_STRENGTH <= strength <= 1.0:
            raise ValueError(f"strength goes from {MIN_STRENGTH} to 1, or is 0 to ignore the structure")

    def __call__(self, structure: torch.Tensor | np.ndarray, **options) -> np.ndarray:
        """Render a whole clip of uint8 RGB frames. Returns frames in the same format.

        The options are those of `stream` without `num_frames`. `fast` works with the streaming weights only.
        """
        return np.concatenate(list(self.iterate(structure, **options)))

    def iterate(self, structure: torch.Tensor | np.ndarray, **options) -> Iterator[np.ndarray]:
        """Render a clip and yield its frames as they are ready: block by block, or window by window when offline."""
        structure, done = _tensor(structure), 0
        if not len(structure):
            raise ValueError("the structure video has no frames")
        parts = self._stream_clip if self.config["mode"] == "streaming" else self._render_windows
        for frames in parts(structure, **options):
            yield frames[: len(structure) - done].cpu().numpy()
            done += len(frames)

    def _stream_clip(self, structure: torch.Tensor, **options) -> Iterator[torch.Tensor]:
        stream, start, end = self.stream(num_frames=len(structure), **options), 0, _full(len(structure))
        while start < end:
            stop = min(start + stream.next_frames, end)
            yield stream.render(_cut(structure, start, stop))
            start = stop

    @torch.inference_mode()
    def _render_windows(
        self, structure, *, prompt, first_frame=None, reference_image=None, strength=1.0, seed=0
    ) -> Iterator[torch.Tensor]:
        """Render with the offline weights, all frames of a window together.

        A clip longer than the training clips is rendered in windows of that length. Neighbours share half of their
        frames and are blended there. Only the first window starts from the first frame, the others take it as a
        reference image.
        """
        self._check_strength(strength)
        model, device = self.transformer, self.device
        reference, role = self._reference(first_frame, reference_image)
        text = model.embed_text(self.encode_prompt(prompt))
        latents = (_full(len(structure)) + 3) // 4
        generator = torch.Generator(device).manual_seed(seed)
        size = (1, model.latent_dim, latents, *model.latent_size)
        noise = torch.randn(size, generator=generator, device=device, dtype=torch.float32)
        relax = structure_relaxation(strength)
        extra = torch.randn(size, generator=generator, device=device, dtype=torch.float32) if relax else None

        window = self.config["window_latents"]
        hop = window // 2
        tail = None  # the end of the last window, waiting to be blended
        for start in range(0, max(1, latents - hop - 1), hop):
            part = slice(start, min(start + window, latents))
            frames = self._render_window(
                _cut(structure, 4 * part.start, 4 * part.stop - 3),
                noise[:, :, part],
                None if extra is None else extra[:, :, part],
                relax,
                strength > 0.0,
                reference,
                REFERENCE_IMAGE if start and role == FIRST_FRAME else role,
                text,
            )
            if tail is not None:
                n = len(tail)
                weight = torch.arange(n, device=device, dtype=torch.float32).view(n, 1, 1, 1) / (n - 1)
                frames[:n] = torch.lerp(tail.to(device), frames[:n], weight)
            if part.stop == latents:
                yield self.to_uint8(frames)
                return
            finished, tail = self.to_uint8(frames[: 4 * hop]), frames[4 * hop :].cpu()
            del frames  # make room on the GPU for the next window
            yield finished

    def _render_window(self, structure, noise, extra, relax, use_structure, reference, role, text) -> torch.Tensor:
        """Denoise one window and read out its frames, [N, 3, 704, 1280] in [-1, 1]."""
        model, device, n = self.transformer, self.device, noise.shape[2]
        if use_structure:
            latent = self.structure_encoder(self.to_pixels(structure).permute(3, 0, 1, 2)[None])
            if relax:
                latent = (1.0 - relax) * latent.float() + relax * extra
        else:
            latent = model.no_structure.expand(-1, -1, n, -1, -1)

        def times(value: float) -> torch.Tensor:
            time = torch.full((1, n), value * 1000, dtype=torch.float32, device=device)
            if role == FIRST_FRAME:
                time[:, 0] = 0.0
            return time

        # The reference and the structure are computed once and read by all steps.
        memory = ClipMemory(len(model.blocks))
        modulation, _ = model.embed_time(torch.zeros(1, 1, device=device))
        tokens = model.patchify(model.no_reference if reference is None else reference, role)
        at = torch.tensor([REFERENCE_POSITION], device=device)
        model(tokens, modulation, at, text, memory.condition(), keys_only=True)
        positions = torch.arange(n, device=device) + VIDEO_POSITION
        modulation, _ = model.embed_time(torch.full((1, n), relax * 1000, dtype=torch.float32, device=device))
        tokens = model.patchify(latent, STRUCTURE if use_structure else NO_STRUCTURE)
        model(tokens, modulation, positions, text, memory.condition(), keys_only=True)

        x = noise.clone()
        grid = interval_times(self.config["num_steps"], self.config["shift"], self.config["last_step"])
        for start, end in pairwise(grid):
            if role == FIRST_FRAME:  # the first frame is given, so it stays clean
                x[:, :, :1] = reference.float()
            modulation, embedding = model.embed_time(times(start))
            hidden = model(model.patchify(x, VIDEO), modulation, positions, text, memory.video())
            x = x + (end - start) * model.velocity(hidden, embedding, times(start), times(end))
        return self.readout.decode(hidden.view(1, n, *model.grid, model.dim))[0].clamp(-1, 1)
