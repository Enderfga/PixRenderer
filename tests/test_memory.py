# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The stream memory gives every block the right history, at a fixed size."""

import pytest
import torch
import torch.nn.functional as F

from pixrenderer.memory import ClipMemory, StreamMemory
from pixrenderer.models.layers import RotaryEmbedding, rotate
from pixrenderer.models.transformer import FIRST_FRAME, STRUCTURE, VIDEO, VIDEO_POSITION


def make(model, **options) -> StreamMemory:
    heads = model.num_heads
    return StreamMemory(
        len(model.blocks), heads, model.dim // heads, model.frame_tokens, model.rotary, dtype=torch.float32,
        device="cpu", **options,
    )


@pytest.mark.parametrize("recent", [3, 4, 6, 9])
def test_blocks_read_the_right_frames(recent):
    memory = StreamMemory(1, 1, 8, 1, RotaryEmbedding(8, 1, 1), recent_frames=recent, dtype=torch.float32, device="cpu")
    size = memory.keys[0].shape

    def tag(role, first, n):  # one token per frame: its role, then its latent frame
        k = torch.zeros(1, 1, n, 8)
        k[0, 0, :, 6], k[0, 0, :, 7] = role, torch.arange(first, first + n)
        return k, k

    memory.reference().attend(0, *tag(0, 0, 1))
    for block in range(40):
        first = 3 * block
        keys, _ = memory.structure(block, 3).attend(0, *tag(1, first, 3))
        assert sorted(map(tuple, keys[0, 0, :, 6:].tolist())) == [(0, 0), *[(1, first + i) for i in range(3)]]
        keys, _ = memory.video(block, 3).attend(0, *tag(2, first, 3))
        frames = sorted({*range(min(first, 3)), *range(max(0, first - recent), first + 3)})
        assert sorted(map(tuple, keys[0, 0, :, 6:].tolist())) == [(0, 0), *[(r, f) for r in (1, 2) for f in frames]]
        assert keys.untyped_storage().data_ptr() == memory.keys[0].untyped_storage().data_ptr(), "read without a copy"
    assert memory.keys[0].shape == size
    assert keys.shape == size, "nothing is kept that is not read"


def test_last_block_can_be_short():
    memory = StreamMemory(1, 1, 8, 1, RotaryEmbedding(8, 1, 1), dtype=torch.float32, device="cpu")
    for block in range(6):
        for role, segment in ((1.0, memory.structure), (2.0, memory.video)):
            x = torch.full((1, 1, 3, 8), role * 100 + block)
            segment(block, 3).attend(0, x, x)
    x = torch.full((1, 1, 1, 8), 7.0)
    memory.structure(6, 1).attend(0, x, x)
    _, values = memory.video(6, 1).attend(0, x, x)
    assert values.shape[2] == 1 + 6 * 4 + 2
    assert not (values[0, 0, :, 0] == 102).any(), "block 2 has left the window"


def test_far_keys_are_rotated():
    """Holding the reference at a distance gives the keys it would have had at the later position."""
    rotary = RotaryEmbedding(24, 2, 3)
    torch.manual_seed(0)
    raw = torch.randn(1, 6, 1, 24)
    key = rotate(raw, rotary(torch.tensor([0]), 1)).transpose(1, 2)
    memory = StreamMemory(1, 1, 24, 6, rotary, dtype=torch.float32, device="cpu", max_distance=38)
    memory.reference().attend(0, key, key)
    memory.structure(20, 3)
    moved = rotate(raw, rotary(torch.tensor([60 - 38]), 60)).transpose(1, 2)
    torch.testing.assert_close(memory.keys[0][:, :, :6], moved, atol=1e-5, rtol=0)


def full_attention(model, segments, text):
    """The renderer without a memory: all segments in one sequence, with an explicit attention mask."""
    s = model.frame_tokens
    roles = [(role, int(p)) for role, _, _, positions in segments for p in positions]
    offset = VIDEO_POSITION
    allowed = torch.zeros(len(roles), len(roles), dtype=torch.bool)
    for i, (role, p) in enumerate(roles):
        block = (p - offset) // 3
        for j, (other, q) in enumerate(roles):
            past = (q - offset) // 3
            near = past == 0 or block - 3 <= past <= block
            if other == "reference":
                allowed[i, j] = True
            elif role == "structure":
                allowed[i, j] = other == "structure" and past == block
            elif role == "clean":
                allowed[i, j] = other in ("structure", "clean") and near and past <= block
            elif role == "noisy":
                allowed[i, j] = near and (other == "structure" and past <= block or other == "clean" and past < block
                                          or other == "noisy" and past == block)
    mask = allowed.repeat_interleave(s, 0).repeat_interleave(s, 1)
    x = torch.cat([tokens for _, tokens, _, _ in segments], dim=1)
    modulation = torch.cat([m for _, _, m, _ in segments], dim=1)
    positions = torch.cat([p for *_, p in segments])
    table = model.rotary(positions, 1000)
    for i, block in enumerate(model.blocks):
        q, k, v, rest = block.project(x, modulation, table)
        x = block.update(x, F.scaled_dot_product_attention(q, k, v, attn_mask=mask), rest, text[i])
    return x


@torch.no_grad()
def test_stream_equals_full_attention(tiny):
    torch.manual_seed(1)
    blocks, n = 6, 18
    text = tiny.embed_text(torch.randn(5, 16))
    latents = torch.randn(4, 1, 8, n, 4, 6)
    times = {"structure": 150.0, "clean": 0.0, "noisy": 600.0}
    at = torch.arange(n) + VIDEO_POSITION
    reference = tiny.patchify(latents[3][:, :, :1], FIRST_FRAME)
    parts = [("reference", reference, tiny.embed_time(torch.zeros(1, 1))[0], at[:1] * 0)]
    for i, (name, time) in enumerate(times.items()):
        tokens = tiny.patchify(latents[i], STRUCTURE if name == "structure" else VIDEO)
        parts.append((name, tokens, tiny.embed_time(torch.full((1, n), time))[0], at))
    want = full_attention(tiny, parts, text)[:, -n * tiny.frame_tokens :]

    memory, got = make(tiny), []
    _, tokens, modulation, position = parts[0]
    tiny(tokens, modulation, position, text, memory.reference(), keys_only=True)
    for block in range(blocks):
        f = slice(3 * block, 3 * block + 3)
        t = slice(f.start * tiny.frame_tokens, f.stop * tiny.frame_tokens)
        structure, clean, noisy = parts[1:]
        tiny(structure[1][:, t], structure[2][:, f], at[f], text, memory.structure(block, 3), keys_only=True)
        got.append(tiny(noisy[1][:, t], noisy[2][:, f], at[f], text, memory.video(block, 3)))
        tiny(clean[1][:, t], clean[2][:, f], at[f], text, memory.video(block, 3), keys_only=True)
    torch.testing.assert_close(torch.cat(got, dim=1), want, atol=2e-4, rtol=0)


@torch.no_grad()
def test_clip_memory_keeps_conditions_only(tiny):
    memory = ClipMemory(1)
    a, b, c = (torch.full((1, 1, n, 4), float(n)) for n in (1, 2, 3))
    assert memory.condition().attend(0, a, a)[0].shape[2] == 1
    assert memory.condition().attend(0, b, b)[0].shape[2] == 3
    for _ in range(2):
        assert memory.video().attend(0, c, c)[0].shape[2] == 6
