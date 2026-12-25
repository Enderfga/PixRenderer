# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The encoders and the readout give the same result chunk by chunk as in one piece."""

import torch

from pixrenderer.models.encoders import AppearanceEncoder, StructureEncoder, TemporalCache
from pixrenderer.models.interval_head import IntervalHead
from pixrenderer.models.readout import PixelReadout


@torch.no_grad()
def test_structure_encoder_streams():
    torch.manual_seed(0)
    encoder = StructureEncoder(dims=(8, 16, 32)).eval()
    video = torch.rand(1, 3, 33, 32, 48) * 2 - 1
    whole = encoder(video)
    assert whole.shape == (1, 48, 9, 2, 3)
    cache = TemporalCache()
    parts = [encoder(x, cache) for x in video.split([9, 12, 12], dim=2)]
    assert [p.shape[2] for p in parts] == [3, 3, 3]
    torch.testing.assert_close(torch.cat(parts, dim=2), whole, atol=1e-5, rtol=0)


@torch.no_grad()
def test_structure_encoder_is_causal():
    torch.manual_seed(0)
    encoder = StructureEncoder(dims=(8, 16, 32)).eval()
    video = torch.rand(1, 3, 21, 32, 48) * 2 - 1
    changed = video.clone()
    changed[:, :, 13:] = -video[:, :, 13:]
    a, b = encoder(video), encoder(changed)
    torch.testing.assert_close(a[:, :, :4], b[:, :, :4])
    assert (a[:, :, 4:] - b[:, :, 4:]).abs().max() > 1e-3


@torch.no_grad()
def test_appearance_encoder_shape():
    assert AppearanceEncoder(dims=(8, 16, 32)).eval()(torch.rand(2, 3, 1, 64, 96)).shape == (2, 48, 1, 4, 6)


@torch.no_grad()
def test_readout_streams():
    torch.manual_seed(0)
    readout = PixelReadout(dim=24, patch_dim=4, grid_dim=12, half_dim=8).eval()
    torch.nn.init.normal_(readout.motion[-1].weight, std=0.1)
    tokens = torch.randn(1, 6, 2, 3, 24)
    whole, _ = readout(tokens)
    assert whole.shape == (1, 21, 3, 64, 96)
    state, parts = None, []
    for item in tokens.split(1, dim=1):
        frames, state = readout(item, state)
        parts.append(frames)
    assert [p.shape[1] for p in parts] == [1, 4, 4, 4, 4, 4]
    torch.testing.assert_close(torch.cat(parts, dim=1), whole, atol=1e-5, rtol=0)


def test_interval_weights():
    head = IntervalHead(8, 4, num_basis=32)
    start = torch.tensor([1000.0, 913.0, 500.0, 300.0, 0.0])
    end = torch.tensor([0.0, 733.0, 499.0, 300.0, 0.0])
    weights = head.coefficients(start, end)
    torch.testing.assert_close(weights.sum(-1), torch.ones(5), atol=1e-5, rtol=0)
    assert weights.min() >= -1e-6


def test_interval_weights_average_over_time():
    """The weights are the mean of the basis functions over the interval, uniformly in shifted time."""
    head = IntervalHead(8, 4, num_basis=16)
    for start, end in ((1000.0, 200.0), (640.0, 130.0), (90.0, 10.0)):
        time = torch.linspace(start, end, 200001, dtype=torch.float64)
        points = head.coefficients(time, time).double()
        mean = (points[1:] + points[:-1]).mean(0) / 2
        got = head.coefficients(torch.tensor(start), torch.tensor(end)).double()
        torch.testing.assert_close(got, mean, atol=2e-5, rtol=0)


@torch.no_grad()
def test_interval_head_with_equal_maps_is_linear():
    torch.manual_seed(0)
    head, plain = IntervalHead(8, 4, num_basis=16), torch.nn.Linear(8, 4)
    head.basis_proj.weight.copy_(plain.weight.repeat(16, 1))
    head.basis_proj.bias.copy_(plain.bias.repeat(16))
    x = torch.randn(2, 3, 5, 8)
    start, end = torch.tensor([[900.0, 500.0, 0.0]] * 2), torch.tensor([[100.0, 400.0, 0.0]] * 2)
    torch.testing.assert_close(head(x, start, end), plain(x), atol=1e-5, rtol=0)
