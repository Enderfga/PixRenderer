# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Collect training windows for a readout.

    python -m tools.capture_readout --list clips.jsonl --weights mine --empty data/empty.safetensors --out windows

The list is the one of tools.encode_samples, and only its `video` field is used. Each video gives 21 frames. The
renderer makes them again from the first frame and a structure that is the same video without detail (averaged over
16 x 16 pixels). What is kept are two small windows: the hidden states of the last sampling step, and the pixels that
the 3D VAE decodes from the latents of the same clip.
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from pixrenderer import PixRenderer
from pixrenderer.video import read_video

from .vae import VAE, LatentCodec

FRAMES, GRID, WINDOW, TOKEN = 21, (22, 40), 7, 32


class Recorder:
    """Takes the place of the readout and keeps the hidden states it is given."""

    def __init__(self):
        self.hidden: list[torch.Tensor] = []

    def decode(self, tokens: torch.Tensor, state=None):
        self.hidden.append(tokens[0])
        frames = 4 * tokens.shape[1] - (3 if state is None else 0)
        return tokens.new_zeros(frames, 3, 1, 1), True


@torch.inference_mode()
def trajectory(renderer: PixRenderer, video: torch.Tensor, text: torch.Tensor, seed: int):
    """Render a clip and return its hidden states [6, 22, 40, 3072] and its latents [48, 6, 44, 80]."""
    pixels = video.permute(0, 3, 1, 2).float()
    rough = F.interpolate(F.avg_pool2d(pixels, 16), size=pixels.shape[-2:], mode="bilinear", align_corners=False)
    rough = rough.round().byte().permute(0, 2, 3, 1)
    renderer.readout = recorder = Recorder()
    stream, done, latents = renderer.stream(prompt=text, first_frame=video[0], seed=seed), 0, []
    while done < len(video):
        n = stream.next_frames
        stream.render(rough[done : done + n], as_uint8=False)
        latents.append(stream.unsaved[2][0])
        done += n
    return torch.cat(recorder.hidden), torch.cat(latents, dim=1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--weights", required=True, help="a folder with streaming weights")
    p.add_argument("--empty", type=Path, required=True, help="embedding of the empty prompt, from tools.encode_text")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", default="0/1", help="which part of the list to do, as index/count")
    p.add_argument("--vae", default=VAE)
    a = p.parse_args()
    part, parts = map(int, a.part.split("/"))
    renderer, vae = PixRenderer.from_pretrained(a.weights, text_encoder=None), LatentCodec(a.vae)
    text = load_file(a.empty)["text"]
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in a.list.read_text().splitlines() if line.strip()]
    for number, row in list(enumerate(rows))[part::parts]:
        video, _ = read_video(a.list.parent / row["video"], FRAMES, crop=True)
        if len(video) < FRAMES:
            continue
        seed = zlib.crc32(row["video"].encode())
        hidden, latent = trajectory(renderer, torch.from_numpy(video).cuda(), text, seed)
        frames = ((vae.decode(latent) + 1) * 127.5).round().byte()
        draw = random.Random(seed)
        first = draw.randrange(5)
        for t in (first, (first + 1) % 5):
            y, x = draw.randrange(GRID[0] - WINDOW + 1), draw.randrange(GRID[1] - WINDOW + 1)
            crop = (slice(y * TOKEN, (y + WINDOW) * TOKEN), slice(x * TOKEN, (x + WINDOW) * TOKEN))
            # Where the window touches the border of the video, the border itself is part of what is trained.
            corner = [0 if v == 0 else 64 if v == n - WINDOW else 32 for v, n in ((y, GRID[0]), (x, GRID[1]))]
            window = {
                "hidden": hidden[t : t + 2, y : y + WINDOW, x : x + WINDOW].to("cpu", torch.bfloat16).contiguous(),
                "frames": frames[4 * t : 4 * t + 5, :, crop[0], crop[1]].cpu().contiguous(),
                "corner": torch.tensor(corner), "start": torch.tensor(t == 0),
            }
            save_file(window, a.out / f"{number:06d}-{t}.safetensors")
        print(row["video"], flush=True)


if __name__ == "__main__":
    main()
