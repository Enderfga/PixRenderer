# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Clips of any length and format go through the whole renderer. The encoder and the readout are stand-ins."""

import numpy as np
import pytest
import torch

from pixrenderer import PixRenderer

COMMON = {"shift": 5.0, "window_latents": 41}
MODES = {
    "streaming": {"mode": "streaming", "num_steps": [2, 2], "last_step": 0.1, "block_frames": 3, "recent_frames": 9,
                  "max_distance": 38, "fast": {"num_steps": [2, 1], "recent_frames": 4}},
    "offline": {"mode": "offline", "num_steps": 2, "last_step": 0.3},
}


class Encoder(torch.nn.Module):
    """Latents that hold the mean grey of their last frame."""

    def forward(self, pixels, cache=None):
        grey = pixels.mean((1, 3, 4))[:, (pixels.shape[2] - 1) % 4 :: 4]
        return grey[:, None, :, None, None].expand(-1, 8, -1, 4, 6)


class Readout(torch.nn.Module):
    """Frames whose grey follows the hidden states."""

    def decode(self, tokens, state=None):
        grey = tokens[0].mean((1, 2, 3)).repeat_interleave(4)[0 if state else 3 :]
        return grey.view(-1, 1, 1, 1).expand(-1, 3, 704, 1280).clone(), True


@pytest.fixture(params=["streaming", "offline"])
def renderer(tiny, request):
    config = {**COMMON, **MODES[request.param]}
    return PixRenderer(config, tiny, Encoder(), torch.nn.Identity(), Readout())


def clip(frames):
    grey = (np.arange(frames) * 7 % 256).astype(np.uint8)
    return np.broadcast_to(grey[:, None, None, None], (frames, 704, 1280, 3)).copy()


@pytest.mark.parametrize("frames", [1, 2, 5, 9, 10, 21, 40, 161, 170])
def test_a_clip_keeps_its_length(renderer, frames):
    out = renderer(clip(frames), prompt=torch.randn(5, 16))
    assert out.shape == (frames, 704, 1280, 3) and out.dtype == np.uint8


def test_arrays_and_tensors_give_the_same_video(renderer):
    video, text = clip(22), torch.randn(5, 16)
    want = renderer(video, prompt=text)
    np.testing.assert_array_equal(renderer(torch.from_numpy(video), prompt=text), want)
    np.testing.assert_array_equal(renderer(video[..., ::-1], prompt=text), want)


def test_a_stream_of_known_length_equals_the_clip(tiny):
    renderer = PixRenderer({**COMMON, **MODES["streaming"]}, tiny, Encoder(), torch.nn.Identity(), Readout())
    video, text = clip(22), torch.randn(5, 16)
    stream, parts, done = renderer.stream(prompt=text, num_frames=22), [], 0
    while done < 21:
        parts.append(stream.render(video[done : done + stream.next_frames]))
        done += len(parts[-1])
    np.testing.assert_array_equal(torch.cat(parts).numpy(), renderer(video, prompt=text)[:21])
    with pytest.raises(ValueError, match="beyond the num_frames"):
        stream.render(clip(12))


def test_a_rejected_block_can_be_sent_again(tiny):
    renderer = PixRenderer({**COMMON, **MODES["streaming"]}, tiny, Encoder(), torch.nn.Identity(), Readout())
    stream = renderer.stream(prompt=torch.randn(5, 16))
    stream.render(clip(9))
    with pytest.raises(ValueError, match="uint8"):
        stream.render(clip(4).astype(np.float32))
    assert len(stream.render(clip(4))) == 4
