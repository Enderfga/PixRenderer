# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Training sees what inference sees, and its losses and adapters do what they say."""

import math
import random
from dataclasses import replace

import pytest
import torch

from pixrenderer.memory import ClipMemory, StreamMemory
from pixrenderer.models.transformer import FIRST_FRAME, STRUCTURE, VIDEO, VIDEO_POSITION
from training.common import Average, add_adapters, merged, trainable
from training.data import coarsen, draw_strength, rotate_hue
from training.distill import backpropagate, rollout
from training.losses import matching_loss
from training.model import Condition, Renderer, attention_groups, use_interval_head, use_linear_head
from training.readout import Windows


@pytest.fixture
def clip(tiny):
    """A renderer, and inputs of 12 latent frames with a given first frame and a loosely followed structure."""
    torch.manual_seed(1)
    size = (1, tiny.latent_dim, 12, *tiny.latent_size)
    x, history, structure, noise = (torch.randn(size) for _ in range(4))
    condition = Condition(torch.randn(5, 16), torch.randn_like(x[:, :, :1]), True, structure, 0.6, noise)
    return Renderer(tiny), x, history, condition


def segment(model, latent, role, time, first, text, memory, keys_only=False):
    n = latent.shape[2]
    positions = torch.arange(first, first + n) if role != FIRST_FRAME else torch.zeros(1, dtype=torch.long)
    modulation, embedding = model.embed_time(time[None])
    return model(model.patchify(latent, role), modulation, positions, text, memory, keys_only=keys_only), embedding


def test_causal_layout_is_what_a_stream_computes(clip):
    model, x, history, c = clip
    net, start, end = model.transformer, torch.tensor(0.7), torch.tensor(0.3)
    whole = model(x, start.expand(12), c, layout="history", history=history, intervals=[(start, end)])[0]

    memory = StreamMemory(
        len(net.blocks), net.num_heads, net.dim // net.num_heads, net.frame_tokens, net.rotary, dtype=torch.float32,
        device="cpu",
    )
    text = net.embed_text(c.text)
    structure = c.strength * c.structure + (1 - c.strength) * c.noise
    segment(net, c.reference, FIRST_FRAME, torch.zeros(1), 0, text, memory.reference(), True)
    for block in range(4):
        part, at = slice(3 * block, 3 * block + 3), 3 * block + VIDEO_POSITION
        relax = torch.full((3,), 1000 * (1 - c.strength))
        segment(net, structure[:, :, part], STRUCTURE, relax, at, text, memory.structure(block, 3), True)
        time = 1000 * c.times(start.expand(12))[part]
        hidden, embedding = segment(net, c.pin(x)[:, :, part], VIDEO, time, at, text, memory.video(block, 3))
        ends = torch.full((1, 3), 1000 * float(end))
        velocity = net.velocity(hidden, embedding, torch.full((1, 3), 700.0), ends)
        assert torch.allclose(velocity, whole[:, :, part], atol=2e-4)
        segment(net, c.pin(history)[:, :, part], VIDEO, torch.zeros(3), at, text, memory.video(block, 3), True)


def test_clip_layout_is_what_the_offline_model_computes(clip):
    model, x, _, c = clip
    net, c = model.transformer, replace(c, strength=1.0, noise=None)
    level = torch.tensor(0.5)
    whole = model(x, level.expand(12), c, intervals=[(level, level)])[0]
    memory, text = ClipMemory(len(net.blocks)), net.embed_text(c.text)
    segment(net, c.reference, FIRST_FRAME, torch.zeros(1), 0, text, memory.condition(), True)
    segment(net, c.structure, STRUCTURE, torch.zeros(12), VIDEO_POSITION, text, memory.condition(), True)
    time = 1000 * c.times(level.expand(12))
    hidden, embedding = segment(net, c.pin(x), VIDEO, time, VIDEO_POSITION, text, memory.video())
    at = torch.full((1, 12), 500.0)
    assert torch.allclose(net.velocity(hidden, embedding, at, at), whole, atol=2e-4)


def test_no_chunk_sees_the_future(clip):
    model, x, _, c = clip
    level = torch.tensor(0.5)
    before = model(x, level.expand(12), c, layout="forcing", intervals=[(level, level)])[0]
    x, structure = x.clone(), c.structure.clone()
    x[:, :, 9:] += 1
    structure[:, :, 9:] += 1
    after = model(x, level.expand(12), replace(c, structure=structure), layout="forcing", intervals=[(level, level)])[0]
    assert torch.equal(before[:, :, :9], after[:, :, :9])
    assert not torch.equal(before[:, :, 9:], after[:, :, 9:])


def test_groups_cover_all_frames_and_forget_old_chunks():
    for layout, streams in (("clip", 2), ("forcing", 2), ("history", 3)):
        for frames in (3, 10, 31, 41):
            groups = attention_groups(layout, frames)
            covered = [f for (a, b), _ in groups for f in range(a, b)]
            assert covered == list(range(1 + streams * frames))
    last = dict(attention_groups("history", 31))[(1 + 62 + 30, 1 + 62 + 31)]
    history = sorted(f - 32 for a, b in last for f in range(a, b) if 32 <= f < 63)
    assert history == [0, 1, 2, *range(21, 30)], "the first chunk and the last three"


def test_interval_head_starts_equal_to_the_linear_one(clip):
    model, x, _, c = clip
    level = torch.tensor(0.8)
    use_linear_head(model.transformer)
    velocity = model(x, level.expand(12), c)
    use_interval_head(model.transformer, num_basis=16)
    for end in (0.8, 0.5, 0.0):
        mean = model(x, level.expand(12), c, intervals=[(level, torch.tensor(end))])[0]
        assert torch.allclose(mean, velocity, atol=1e-4)


def test_adapters_start_at_zero_and_merge(clip):
    model, x, _, c = clip
    level = torch.tensor(0.8)

    def velocity(renderer):
        with torch.no_grad():
            return renderer(x, level.expand(12), c, intervals=[(level, torch.tensor(0.2))])[0]

    before = velocity(model)
    add_adapters(model, rank=4, seed=0)
    assert torch.equal(velocity(model), before)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(names) == 2 * (10 * len(model.transformer.blocks) + 1)
    for name, p in model.named_parameters():
        if name.endswith(".up"):
            torch.nn.init.normal_(p, std=0.05)
    adapted = velocity(model)
    assert not torch.allclose(adapted, before, atol=1e-3)
    plain = Renderer(type(model.transformer)(
        dim=48, ffn_dim=96, num_heads=2, num_layers=3, latent_dim=8, text_dim=16, text_tokens=8, time_dim=16,
        latent_size=(4, 6), num_basis=16,
    ))
    plain.load_state_dict(merged(model.state_dict()))
    assert torch.allclose(velocity(plain), adapted, atol=1e-4)


def test_matching_loss_has_the_given_gradient(clip):
    _, x, history, c = clip
    x = x.requires_grad_()
    matching_loss(c, x, history).backward()
    expected = history / history[:, :, 1:].numel()
    expected[:, :, 0] = 0  # the given first frame is not trained
    assert torch.allclose(x.grad, expected, atol=1e-7)


@pytest.mark.parametrize("exit_step", [0, 3])
def test_the_repeated_step_of_distillation(clip, exit_step):
    model, _, _, c = clip
    add_adapters(model, rank=2, seed=0)
    clean, inputs = rollout(model, c, 12, [1.0, 0.9, 0.7, 0.1, 0.0], exit_step)
    times = [1.0, 0.9, 0.7, 0.1, 0.0][exit_step : exit_step + 2]
    assert backpropagate(model, c, clean, inputs, torch.ones_like(clean), *times) < 1e-4
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable(model))


def test_averages():
    model = torch.nn.Linear(1, 1, bias=False)
    ema = Average(model, 0.1, "power")
    assert ema.rate(1) == 0.0 and 0.9 < ema.rate(200) < 1.0
    ema = Average(model, 0.99, "warm")
    assert ema.rate(1) == pytest.approx(2 / 11) and ema.rate(10**6) == 0.99
    with torch.no_grad():
        model.weight.fill_(3.0)
    with ema.applied():
        assert model.weight.item() != 3.0
    assert model.weight.item() == 3.0


def test_hue_rotation_keeps_greys_and_brightness():
    grey = torch.rand(1, 1, 2, 4, 4).expand(1, 3, 2, 4, 4) * 2 - 1
    assert torch.allclose(rotate_hue(grey, 1.0), grey, atol=1e-5)
    colour = 0.4 * torch.rand(1, 3, 2, 4, 4) - 0.2
    turned = rotate_hue(colour, 2.0)
    weights = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1, 1)
    assert torch.allclose((turned * weights).sum(1), (colour * weights).sum(1), atol=1e-4)
    assert torch.allclose(rotate_hue(turned, 2 * math.pi - 2.0), colour, atol=1e-4)


def test_strengths_and_coarsening():
    draw = random.Random(0)
    dense, sparse = ([draw_strength(kind, draw) for _ in range(20000)] for kind in ("dense", "sparse"))
    assert min(dense) >= 0.25 and min(sparse) >= 0.35
    assert sum(s == 1.0 for s in dense) / len(dense) == pytest.approx(0.3575, abs=0.02)
    assert sum(s < 0.85 for s in dense) / len(dense) == pytest.approx(0.45, abs=0.02)
    video = torch.rand(1, 3, 5, 64, 96) * 2 - 1
    for _ in range(4):
        assert coarsen(video, 0.3, draw).shape == video.shape


def test_readout_training_sees_every_window():
    """Also when the number of windows is a multiple of five, the period of the steps that look at clip starts."""
    windows = Windows.__new__(Windows)
    windows.start, windows.inside = (
        [{k: torch.tensor(i) for k in ("hidden", "frames", "corner")} for i in range(n)] for n in (20, 25)
    )
    seen = {True: set(), False: set()}
    for step in range(1, 61):
        start, (hidden, *_) = windows.batch(step, 4)
        seen[start].update(hidden.tolist())
    assert seen == {True: set(range(20)), False: set(range(25))}
