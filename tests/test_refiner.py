# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The 4K refiner reads the right windows and gives every frame of a clip once, whatever its length."""

import numpy as np
import pytest
import torch

import pixrenderer.refiner
from pixrenderer.models.refiner import (
    HISTORY,
    RefinerTransformer,
    choose_windows,
    join_windows,
    nearby,
    sparse_attention,
    split_windows,
)


@pytest.fixture
def refiner(monkeypatch) -> pixrenderer.refiner.Refiner:
    """A small refiner with random weights, for frames of 40 x 128."""
    monkeypatch.setattr(pixrenderer.refiner, "HEIGHT", 40)
    monkeypatch.setattr(pixrenderer.refiner, "WIDTH", 128)
    torch.manual_seed(0)
    model = RefinerTransformer(
        dim=24, ffn_dim=32, num_heads=2, num_layers=2, latent_dim=4, prompt_tokens=5, grid=(8, 24), encoder_dims=(8, 8),
        readout={"patch_dim": 2, "grid_dim": 4, "half_dim": 2},
    )
    for block in model.blocks:
        torch.nn.init.normal_(block.prompt_keys)
        torch.nn.init.normal_(block.prompt_values)
    return pixrenderer.refiner.Refiner(model.eval().requires_grad_(False))


def clip(length: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (length, 40, 128, 3), np.uint8)


def test_windows_and_back():
    x = torch.arange(2 * 4 * 16 * 24 * 3).view(1, 2, 4 * 16 * 24, 3)
    windows = split_windows(x, 4, 16, 24)
    assert windows.shape == (2, 2 * 2 * 3, 128, 3)
    video = x.view(2, 4, 16, 24, 3)
    torch.testing.assert_close(windows[1, 4], video[1, :2, 8:16, 8:16].reshape(128, 3))
    torch.testing.assert_close(join_windows(windows.flatten(1, 2)[None], 4, 16, 24), x)


def test_choice_of_windows():
    near = nearby(3, 20, torch.device("cpu"))
    assert near[0].view(3, 20).sum(1).tolist() == [6, 6, 6] and near[10].view(3, 20).sum(1).tolist() == [11, 11, 11]
    torch.manual_seed(0)
    query, key = torch.randn(2, 60, 8), torch.randn(2, 240, 8)
    chosen = choose_windows(query, key, near, pairs=100)
    assert chosen.shape == (2, 60, 240) and chosen.sum((1, 2)).tolist() == [99, 99]
    assert not chosen[:, ~near.repeat(1, 4)].any()


@pytest.mark.parametrize("length", [1, 21, 22, 37])
def test_every_frame_once(refiner, length):
    parts = list(refiner(clip(length)))
    assert [len(p) for p in parts] == [min(21, length), *[min(8, length - start) for start in range(21, length, 8)]]
    assert all(p.shape[1:] == (120, 384, 3) and p.dtype == np.uint8 for p in parts)


def test_looks_four_frames_ahead(refiner):
    """The first 21 frames are made from 25, and later input changes later output only."""
    a, b = clip(37), clip(37)
    b[25:] = 255 - b[25:]
    (first, *later), (same, *other) = refiner(a), refiner(b)
    assert np.array_equal(first, same) and not np.array_equal(later[0], other[0])


def test_history_has_a_fixed_length(refiner, monkeypatch):
    seen = []
    forward = RefinerTransformer.forward
    monkeypatch.setattr(RefinerTransformer, "forward", lambda self, *a: (forward(self, *a), seen.append(a[3]))[0])
    list(refiner(clip(45)))
    assert len(seen) == 4 and all(len(past) == HISTORY for past in seen[-1])


def test_rejects_other_sizes(refiner):
    with pytest.raises(ValueError):
        next(refiner(np.zeros((3, 40, 120, 3), np.uint8)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the sparse kernel runs on CUDA")
def test_sparse_kernel():
    """It agrees with a full mask, also after PyTorch has given up compiling it for ever new sizes."""
    torch.manual_seed(0)
    for keys in range(6, 18):
        q, k, v = (torch.randn(2, n, 128, 32) for n in (6, keys, keys))
        chosen = torch.rand(2, 6, keys) < 0.5
        chosen[:, :, 0], chosen[0, 1] = True, False  # one window reads nothing
        got = sparse_attention(q.cuda(), k.cuda(), v.cuda(), chosen.cuda()).cpu()
        want = sparse_attention(q, k, v, chosen)
        assert (got - want).norm() < 0.01 * want.norm()
