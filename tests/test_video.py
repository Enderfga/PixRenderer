# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from pixrenderer.streaming import Stream
from pixrenderer.video import VideoWriter, read_video


@pytest.mark.parametrize(("source", "frames"), [(60, [0, 2, 5, 8]), (24, range(10)), (12, [0, 0, 1, 2, 2, 2, 3, 4, 4])])
def test_videos_are_brought_to_24_frames_per_second(tmp_path, source, frames):
    grey = np.arange(10, dtype=np.uint8) * 20 + 30
    with VideoWriter(tmp_path / "grey.mp4", source, crf=1) as video:
        video.write(np.broadcast_to(grey[:, None, None, None], (10, 704, 1280, 3)))
    read, fps = read_video(tmp_path / "grey.mp4", fps=24)
    assert fps == 24
    found = np.abs(read[:, 300, 600, :1].astype(int) - grey[None].astype(int)).argmin(1)
    assert found[: len(frames)].tolist() == list(frames)
    assert len(read_video(tmp_path / "grey.mp4", max_frames=3, fps=24)[0]) == 3


def test_a_short_block_ends_the_stream():
    stream = Stream.__new__(Stream)
    stream.block_frames, stream.block, stream.ended = 3, 0, False
    assert stream.next_frames == 9
    with pytest.raises(ValueError, match="takes 9 structure frames"):
        stream.render(np.zeros((7, 1), np.uint8))
    stream.block, stream.ended = 1, True
    assert stream.next_frames == 12
    with pytest.raises(ValueError, match="ended this stream"):
        stream.render(np.zeros((12, 1), np.uint8))
