# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The renderer over whole clips.

At inference the segments of a clip arrive one after another and find the keys and values of earlier segments in
memory. In training all segments are known, so they run side by side in one sequence, and every group of tokens reads
exactly what it would find in memory. There are three layouts:

    clip      reference | structure | video                every frame reads all frames (stage 1 and the offline model)
    forcing   reference | structure | video                chunk by chunk, earlier chunks are as noisy as they are
    history   reference | structure | history | video      chunk by chunk, earlier chunks are read from a clean copy
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from pixrenderer.models.encoders import StructureEncoder
from pixrenderer.models.interval_head import IntervalHead
from pixrenderer.models.transformer import (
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
from pixrenderer.streaming import structure_relaxation

Group = tuple[tuple[int, int], list[tuple[int, int]]]  # the frames of a group, and the frames it reads


def attention_groups(layout: str, frames: int, chunk: int = 3, recent: int = 3) -> list[Group]:
    """Which frames of the sequence every group of frames reads. A chunk looks back at the first and `recent` chunks."""
    reference, structure, video = (0, 1), 1, 1 + frames
    if layout == "clip":
        return [(reference, [reference]), ((1, video), [(0, video)]), ((video, video + frames), [(0, video + frames)])]

    spans = [(a, min(a + chunk, frames)) for a in range(0, frames, chunk)]
    reach = [[p for p in range(c + 1) if p == 0 or p >= c - recent] for c in range(len(spans))]

    def at(offset: int, chunks: list[int]) -> list[tuple[int, int]]:
        return [(offset + spans[c][0], offset + spans[c][1]) for c in chunks]

    chunks = range(len(spans))
    groups = [(reference, [reference])] + [(at(structure, [c])[0], [reference, *at(structure, [c])]) for c in chunks]
    if layout == "forcing":
        return groups + [
            (at(video, [c])[0], [reference, *at(structure, reach[c]), *at(video, reach[c])]) for c in chunks
        ]
    if layout == "history":
        history, video = video, video + frames
        groups += [(at(history, [c])[0], [reference, *at(structure, reach[c]), *at(history, reach[c])]) for c in chunks]
        return groups + [
            (at(video, [c])[0], [reference, *at(structure, reach[c]), *at(history, reach[c][:-1]), *at(video, [c])])
            for c in chunks
        ]
    raise ValueError(f"unknown layout {layout!r}")


def grouped_attention(query, key, value, *, groups: list[Group], frame_tokens: int) -> torch.Tensor:
    """Attention in which every group of frames reads its own set of frames. No mask is ever built."""
    s, out = frame_tokens, []
    for (start, end), read in groups:
        keys = torch.cat([key[:, :, a * s : b * s] for a, b in read], dim=2)
        values = torch.cat([value[:, :, a * s : b * s] for a, b in read], dim=2)
        out.append(F.scaled_dot_product_attention(query[:, :, start * s : end * s], keys, values))
    return torch.cat(out, dim=2)


@dataclass
class Condition:
    """What one clip is rendered from. A batch holds one clip."""

    text: torch.Tensor  # [tokens, 4096]
    reference: torch.Tensor | None = None  # a latent frame, [1, 48, 1, 44, 80]
    first: bool = False  # the reference is the first frame of the clip, which then stays fixed
    structure: torch.Tensor | None = None  # latents [1, 48, F, 44, 80], or pixels [1, 3, T, 704, 1280] to be encoded
    strength: float = 1.0
    noise: torch.Tensor | None = None  # what the structure latents are mixed with below strength 1

    def pin(self, x: torch.Tensor) -> torch.Tensor:
        """Put the given first frame into a clip."""
        return torch.cat([self.reference.to(x.dtype), x[:, :, 1:]], dim=2) if self.first else x

    def times(self, time: torch.Tensor) -> torch.Tensor:
        """Times of the frames of a clip. A given first frame is clean."""
        return torch.cat([torch.zeros_like(time[:1]), time[1:]]) if self.first else time

    def mean(self, x: torch.Tensor) -> torch.Tensor:
        """The mean of [1, C, F, H, W] over the frames that are really rendered."""
        return x[:, :, 1:].mean() if self.first else x.mean()

    def prefix(self, frames: int) -> Condition:
        cut = [None if x is None else x[:, :, :frames] for x in (self.structure, self.noise)]
        return replace(self, structure=cut[0], noise=cut[1])


class Renderer(nn.Module):
    """The transformer with what training adds: a structure encoder that learns with it, and the alignment head."""

    def __init__(
        self,
        transformer: RendererTransformer,
        structure_encoder: StructureEncoder | None = None,
        align_layer: int | None = None,
        align_dim: int = 1024,
    ):
        super().__init__()
        self.transformer, self.structure_encoder, self.align_layer = transformer, structure_encoder, align_layer
        self.align = None
        if align_layer is not None:
            dim = transformer.dim
            self.align = nn.Sequential(
                nn.LayerNorm(dim, eps=1e-6), nn.Linear(dim, 2048), nn.SiLU(), nn.Linear(2048, align_dim)
            )

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        layout: str = "clip",
        history: torch.Tensor | None = None,
        history_time: torch.Tensor | None = None,
        intervals: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        align_frames: list[int] | None = None,
    ):
        """The velocity (noise minus data) of the noisy clip x, [1, 48, F, 44, 80], in float32.

        `time` holds one noise level in [0, 1] per frame. A model with an interval head takes `intervals`, pairs of
        scalar times, and returns one mean velocity for each. With `align_frames` it also returns the features of these
        latent frames for the alignment loss.
        """
        model, frames, device = self.transformer, x.shape[2], x.device
        structure, relax = condition.structure, structure_relaxation(condition.strength)
        if structure is None:
            structure, relax = model.no_structure.expand(-1, -1, frames, -1, -1), 0.0
        elif structure.shape[1] == 3 and torch.is_grad_enabled():  # its features are large, so they are not kept
            structure = checkpoint(self.structure_encoder, structure, use_reentrant=False)
        elif structure.shape[1] == 3:
            structure = self.structure_encoder(structure)
        if relax:
            noise = torch.randn_like(structure, dtype=torch.float32) if condition.noise is None else condition.noise
            structure = (1.0 - relax) * structure.float() + relax * noise
        reference = model.no_reference if condition.reference is None else condition.reference

        role = NO_REFERENCE if condition.reference is None else FIRST_FRAME if condition.first else REFERENCE_IMAGE
        segments = [(reference, role, time.new_zeros(1))]
        role = NO_STRUCTURE if condition.structure is None else STRUCTURE
        segments += [(structure, role, time.new_full((frames,), relax))]
        if layout == "history":
            past = time.new_zeros(frames) if history_time is None else history_time
            segments += [(condition.pin(history), VIDEO, condition.times(past))]
        segments += [(condition.pin(x), VIDEO, condition.times(time))]

        tokens = torch.cat([model.patchify(latent, role) for latent, role, _ in segments], dim=1)
        if torch.is_grad_enabled():
            # Ranks render different clips, but all of them need a gradient for the same parameters.
            optional = [model.no_reference, model.no_structure, model.role_embedding.weight]
            optional += [] if self.structure_encoder is None else list(self.structure_encoder.parameters())
            tokens = tokens + 0.0 * sum(p.sum() for p in optional if p.requires_grad)
        modulation, embedding = model.embed_time(1000 * torch.cat([t for _, _, t in segments])[None])
        clip = torch.arange(frames, device=device) + VIDEO_POSITION
        positions = torch.cat([torch.tensor([REFERENCE_POSITION], device=device), clip.repeat(len(segments) - 1)])
        table = model.rotary(positions, VIDEO_POSITION + frames)
        text = condition.text.to(device, model.dtype)
        text = model.text_embedding(F.pad(text, (0, 0, 0, model.text_tokens - len(text)))[None])
        groups = attention_groups(layout, frames)
        attend = partial(grouped_attention, groups=groups, frame_tokens=model.frame_tokens)

        aligned = None
        for i, block in enumerate(model.blocks):
            if torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, modulation, table, text, attend, use_reentrant=False)
            else:
                tokens = block(tokens, modulation, table, text, attend)
            if align_frames is not None and i == self.align_layer:
                video = tokens[:, -frames * model.frame_tokens :].unflatten(1, (frames, -1))
                aligned = self.align(video[:, align_frames]).float()

        hidden = model.head.features(tokens[:, -frames * model.frame_tokens :], embedding[:, -frames:])
        if isinstance(model.head.head, IntervalHead):
            pairs = [(1000 * a.view(1, 1), 1000 * b.view(1, 1)) for a, b in intervals]
            out = [model.head.head(hidden[:, None], a, b)[:, 0] for a, b in pairs]
        else:
            out = [model.head.head(hidden)]
        out = [model.unpatchify(y.unflatten(1, (frames, -1))).float() for y in out]
        velocity = out if intervals is not None else out[0]
        return velocity if align_frames is None else (velocity, aligned)


def use_linear_head(transformer: RendererTransformer) -> None:
    """Give the transformer the plain output layer of Wan2.2, which predicts the velocity at a single time."""
    old = transformer.head.head
    transformer.head.head = nn.Linear(old.in_features, old.out_features, device=old.basis_proj.weight.device)


def use_interval_head(transformer: RendererTransformer, num_basis: int = 128, shift: float = 5.0) -> None:
    """Replace the plain output layer by an interval head that starts out equal to it.

    Every basis map is a copy of the layer. The weights of the maps add up to one, so any interval gives its velocity.
    """
    old = transformer.head.head
    new = IntervalHead(old.in_features, old.out_features, num_basis, shift).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        new.basis_proj.weight.copy_(old.weight.repeat(num_basis, 1))
        new.basis_proj.bias.copy_(old.bias.repeat(num_basis))
    transformer.head.head = new
