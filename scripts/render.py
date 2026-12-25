# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Render a structure video from the command line.

    python scripts/render.py --structure structure.mp4 --first-frame first.png --prompt prompt.txt --out render.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixrenderer.pipeline import MIN_STRENGTH, TEXT_ENCODER, WEIGHTS, PixRenderer
from pixrenderer.refiner import Refiner
from pixrenderer.video import VideoWriter, read_image, read_video

FPS = 24  # what the model was trained at


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True, help="the structure video, brought to 24 frames per second")
    p.add_argument("--prompt", required=True, help="the prompt, or a text file with it")
    look = p.add_mutually_exclusive_group()
    look.add_argument("--first-frame", help="an image of the first frame, as it should look")
    look.add_argument("--reference-image", help="an image that shows the look but is not a frame of the video")
    p.add_argument("--out", default="render.mp4")
    p.add_argument("--strength", type=float, default=1.0, help="how strictly to follow the structure, 0.25 to 1")
    p.add_argument("--variant", choices=("streaming", "offline"), default="streaming")
    p.add_argument("--fast", action="store_true", help="three steps per block after the first (streaming only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-frames", type=int, help="render only the start of the structure video")
    p.add_argument("--crop", action="store_true", help="crop inputs to 20:11 instead of stretching them")
    p.add_argument("--side-by-side", action="store_true", help="write the structure next to the render")
    p.add_argument("--upscale", action="store_true", help="also write the render at 3840 x 2112, to OUT with _4k added")
    p.add_argument("--weights", default=WEIGHTS, help="Hugging Face repository or local folder")
    p.add_argument("--text-encoder", default=TEXT_ENCODER, help="Hugging Face repository or local folder")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    a = parse()
    if a.fast and a.variant == "offline":
        raise SystemExit("--fast works with the streaming model only")
    if a.strength != 0 and not MIN_STRENGTH <= a.strength <= 1:
        raise SystemExit(f"--strength goes from {MIN_STRENGTH} to 1, or is 0 to ignore the structure")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU was found")
    prompt = Path(a.prompt).read_text().strip() if a.prompt.endswith(".txt") else a.prompt
    structure, fps = read_video(a.structure, a.max_frames, a.crop, fps=FPS)
    options = {"prompt": prompt, "strength": a.strength, "seed": a.seed}
    if a.first_frame:
        options["first_frame"] = read_image(a.first_frame, a.crop)
    if a.reference_image:
        options["reference_image"] = read_image(a.reference_image, a.crop)
    if a.fast:
        options["fast"] = True

    renderer = PixRenderer.from_pretrained(a.weights, a.variant, a.text_encoder, a.device)
    done, first, start, clip = 0, 0, 0.0, []
    with VideoWriter(a.out, fps) as video:
        for frames in renderer.iterate(structure, **options):
            source = structure[done : done + len(frames)]
            video.write(np.concatenate([source, frames], axis=2) if a.side_by_side else frames)
            if a.upscale:
                clip.append(frames)
            done += len(frames)
            speed = f", {(done - first) / (time.perf_counter() - start):.1f} FPS" if first else ""
            print(f"\r{done}/{len(structure)} frames{speed}", end="", flush=True)
            if not first:  # the first block also pays for the prompt and for warming up
                first, start = done, time.perf_counter()
    print(f"\nwrote {a.out}")
    if a.upscale:
        del renderer
        torch.cuda.empty_cache()
        upscale(np.concatenate(clip), fps, Path(a.out), a)


def upscale(clip: np.ndarray, fps: float, out: Path, a: argparse.Namespace) -> None:
    refiner, done = Refiner.from_pretrained(a.weights, a.device), 0
    out = out.with_name(out.stem + "_4k" + out.suffix)
    with VideoWriter(out, fps) as video:
        for frames in refiner(clip):
            video.write(frames)
            done += len(frames)
            print(f"\r{done}/{len(clip)} frames at 4K", end="", flush=True)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
