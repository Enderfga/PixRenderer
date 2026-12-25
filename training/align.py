# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The alignment loss of stages 1 and 2: hidden states learn to predict features of a frozen vision encoder.

The features come from the vision encoder that EdenLive releases (https://huggingface.co/VAST-AI/EdenLive, folder
`vision-encoder`), a fine-tuned DINOv3 ViT-L/16 with a linear projection. It is used in training only and has a license
of its own, the DINOv3 License.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class VisionEncoder(nn.Module):
    def __init__(self, folder: str | Path):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        folder = Path(folder)
        state = load_file(folder / "projection.safetensors")
        state = {k.removeprefix("model.module.encoder."): v for k, v in state.items()}
        self.backbone = AutoModel.from_config(AutoConfig.from_pretrained(folder / "backbone"))
        own = self.backbone.state_dict()
        weights = {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
        weights = {k if k in own else f"model.{k}": v for k, v in weights.items()}
        self.backbone.load_state_dict(weights, strict=True)
        out_dim, dim = state["patch_projection.weight"].shape
        self.project = nn.Linear(dim, out_dim)
        self.project.load_state_dict({k: state[f"patch_projection.{k}"] for k in ("weight", "bias")})
        self.skip = 1 + self.backbone.config.num_register_tokens

    @torch.no_grad()
    def forward(self, images: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """uint8 images [N, 3, 480, 832] to unit features on a grid, [N, grid height, grid width, dim]."""
        x = images.float() / 255
        x = (x - x.new_tensor(MEAN).view(3, 1, 1)) / x.new_tensor(STD).view(3, 1, 1)
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            patches = self.backbone(pixel_values=x).last_hidden_state[:, self.skip :]
            patches = F.normalize(self.project(patches), dim=-1).float()
        patches = patches.unflatten(1, (images.shape[-2] // 16, images.shape[-1] // 16)).permute(0, 3, 1, 2)
        patches = F.interpolate(patches, size=grid, mode="bilinear", align_corners=False)
        return F.normalize(patches.permute(0, 2, 3, 1), dim=-1, eps=1e-6)


def alignment_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """One minus the cosine similarity. predicted [1, N, tokens, dim], target [N, H, W, dim]."""
    return (1 - (F.normalize(predicted[0], dim=-1, eps=1e-6) * target.flatten(1, 2)).sum(-1)).mean()
