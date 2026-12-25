# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from pixrenderer.models.transformer import RendererTransformer


@pytest.fixture
def tiny() -> RendererTransformer:
    """A small transformer in float32 with random weights, for tests on the CPU."""
    torch.manual_seed(0)
    model = RendererTransformer(
        dim=48, ffn_dim=96, num_heads=2, num_layers=3, latent_dim=8, text_dim=16, text_tokens=8, time_dim=16,
        latent_size=(4, 6), num_basis=16,
    )
    torch.nn.init.normal_(model.role_embedding.weight, std=0.2)
    return model.eval().requires_grad_(False)
