# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Reading and writing videos and images at the size the renderer works at."""

from __future__ import annotations

from pathlib import Path

import numpy as np

HEIGHT, WIDTH = 704, 1280


def fit(image: np.ndarray, crop: bool) -> np.ndarray:
    """Resize to 1280 x 704. With `crop`, cut the borders first so that nothing is stretched."""
    import cv2

    h, w = image.shape[:2]
    if (h, w) == (HEIGHT, WIDTH):
        return image
    if crop:
        ch, cw = min(h, round(w * HEIGHT / WIDTH)), min(w, round(h * WIDTH / HEIGHT))
        top, left = (h - ch) // 2, (w - cw) // 2
        image = image[top : top + ch, left : left + cw]
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def read_image(path: str | Path, crop: bool = False) -> np.ndarray:
    """An RGB image as uint8 [704, 1280, 3]."""
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(fit(image, crop), cv2.COLOR_BGR2RGB)


def read_video(
    path: str | Path, max_frames: int | None = None, crop: bool = False, fps: float | None = None
) -> tuple[np.ndarray, float]:
    """An RGB video as uint8 [N, 704, 1280, 3] and its frame rate.

    With `fps`, the video is brought to that frame rate by dropping or repeating frames.
    """
    import cv2

    capture = cv2.VideoCapture(str(path))
    source = capture.get(cv2.CAP_PROP_FPS) or 24.0
    step = source / fps if fps else 1.0
    frames, index = [], 0
    while max_frames is None or len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        while round(len(frames) * step) == index and (max_frames is None or len(frames) < max_frames):
            frames.append(cv2.cvtColor(fit(frame, crop), cv2.COLOR_BGR2RGB))
        index += 1
    capture.release()
    if not frames:
        raise FileNotFoundError(f"cannot read video {path}")
    return np.stack(frames), fps or source


class VideoWriter:
    """Writes uint8 RGB frames to an H.264 file as they arrive."""

    def __init__(self, path: str | Path, fps: float = 24.0, crf: int = 16):
        import imageio_ffmpeg

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._size: tuple[int, int] | None = None
        self._open = lambda size: imageio_ffmpeg.write_frames(
            str(path), size, fps=fps, codec="libx264", quality=None, macro_block_size=1,
            output_params=["-crf", str(crf), "-movflags", "+faststart"],
        )
        self._writer = None

    def write(self, frames: np.ndarray) -> None:
        if self._writer is None:
            self._writer = self._open((frames.shape[2], frames.shape[1]))
            self._writer.send(None)
        for frame in frames:
            self._writer.send(np.ascontiguousarray(frame))

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
