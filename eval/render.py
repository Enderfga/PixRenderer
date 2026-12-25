# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Render all cases of a benchmark, in the folder layout that its scorer reads.

    python eval/render.py worlddraft --data worlddraft --out renders/worlddraft/seed1/pixrenderer --seed 20261201

To share the work among several GPUs, start one process on each with its own `--shard i/n`. Finished cases are skipped,
so every seed needs a folder of its own.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.cases import BENCHMARKS, cases
from pixrenderer import PixRenderer
from pixrenderer.pipeline import TEXT_ENCODER, WEIGHTS
from pixrenderer.video import VideoWriter, read_image, read_video

FPS = 24


def sample(video: np.ndarray, frames: int) -> np.ndarray:
    """Spread the frames of a structure video evenly over the frames to render."""
    return video[np.linspace(0, len(video) - 1, frames).round().astype(int)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", choices=BENCHMARKS, metavar="benchmark", help=", ".join(BENCHMARKS))
    p.add_argument("--data", required=True, help="the benchmark's data, see cases.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261201, help="the paper averages 20261201, 20261202 and 20261203")
    p.add_argument("--variant", choices=("streaming", "offline"), default="streaming")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--shard", default="0/1", help="i/n renders every n-th case, starting from case i")
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--text-encoder", default=TEXT_ENCODER)
    a = p.parse_args()

    index, count = map(int, a.shard.split("/"))
    mine = cases(a.benchmark, a.data)[index::count]
    todo = [c for c in mine if not (a.out / c.output).exists()]
    print(f"{len(mine) - len(todo)} of {len(mine)} cases are already in {a.out}", flush=True)
    renderer = PixRenderer.from_pretrained(a.weights, a.variant, a.text_encoder)
    for i, case in enumerate(todo):
        structure = sample(read_video(case.structure)[0], case.frames)
        first = read_image(case.first_frame) if case.first_frame else None
        target = a.out / case.output
        part = target.with_suffix(".part.mp4")
        with VideoWriter(part, FPS) as video:
            for frames in renderer.iterate(
                structure, prompt=case.prompt, first_frame=first, strength=a.strength, seed=a.seed
            ):
                video.write(frames)
        part.replace(target)
        print(f"{i + 1}/{len(todo)} {case.output}", flush=True)


if __name__ == "__main__":
    main()
