# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The 3D VAE of Wan2.2-TI2V-5B, through diffusers. It prepares training data and is not used at inference."""

from __future__ import annotations

import torch

VAE = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


class LatentCodec:
    """Pixels [N, 3, H, W] in [-1, 1] to normalized latents [48, F, H / 16, W / 16], and back."""

    def __init__(self, name: str = VAE, device: str = "cuda"):
        from diffusers import AutoencoderKLWan

        self.vae = AutoencoderKLWan.from_pretrained(name, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
        self.mean, self.std = (
            torch.tensor(v, device=device).view(1, -1, 1, 1, 1)
            for v in (self.vae.config.latents_mean, self.vae.config.latents_std)
        )

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        x = pixels.transpose(0, 1)[None].to(self.vae.device, torch.bfloat16)
        return ((self.vae.encode(x).latent_dist.mode().float() - self.mean) / self.std)[0]

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        z = latent[None].to(self.vae.device).float() * self.std + self.mean
        return self.vae.decode(z.to(torch.bfloat16)).sample[0].float().clamp(-1, 1).transpose(0, 1)
