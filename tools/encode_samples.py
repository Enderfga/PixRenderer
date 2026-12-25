# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Encode videos and their structure videos into training samples.

    python -m tools.encode_samples --list clips.jsonl --out data --text-encoder <Wan2.2-TI2V-5B folder>

Every line of the list is one clip:

    {"video": "a.mp4", "structure": "a_depth.mp4", "kind": "dense", "prompt": "..."}

Paths are relative to the list. `kind` is dense, sparse or none (no structure video). Optional: `reference`, an image
from outside the clip that shows the same look, and `start`, the first frame to use. Videos are brought to 24 frames per
second and cropped to 20:11, and a clip needs 121 or 161 of these frames. Run several copies with `--part 0/8`,
`--part 1/8`, ... to share the work.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import tarfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save as tensors_to_bytes

from pixrenderer.models.text_encoder import TextEncoder
from pixrenderer.pipeline import TEXT_ENCODER, TEXT_FILES, _download
from pixrenderer.video import read_image, read_video

from .vae import VAE, LatentCodec


def jpeg(image: np.ndarray, quality: int = 95) -> bytes:
    import cv2

    return cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def mp4(frames: np.ndarray) -> bytes:
    """H.264 at a quality where thin lines of the structure survive."""
    import av

    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as file:
        stream = file.add_stream("libx264", rate=24, options={"crf": "12", "preset": "fast"})
        stream.height, stream.width, stream.pix_fmt = *frames.shape[1:3], "yuv444p"
        for frame in frames:
            file.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        file.mux(stream.encode())
    return out.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", default="0/1", help="which part of the list to do, as index/count")
    p.add_argument("--shard-size", type=int, default=64, help="clips per tar file")
    p.add_argument("--text-encoder", default=TEXT_ENCODER)
    p.add_argument("--vae", default=VAE)
    a = p.parse_args()
    part, parts = map(int, a.part.split("/"))
    rows = [json.loads(line) for line in a.list.read_text().splitlines() if line.strip()][part::parts]

    import cv2

    folder = _download(a.text_encoder, [TEXT_FILES[0], TEXT_FILES[1] + "/*"])
    text = TextEncoder.from_wan(str(folder / TEXT_FILES[0]), str(folder / TEXT_FILES[1]), "cuda")
    vae, writers, counts = LatentCodec(a.vae), {}, {}
    for i, row in enumerate(rows):
        path, start = a.list.parent, row.get("start", 0)
        kind, sources = row["kind"], [row["video"]] + ([row["structure"]] if row["kind"] != "none" else [])
        clips = [read_video(path / name, start + 161, crop=True, fps=24)[0][start:] for name in sources]
        length = min(map(len, clips))
        if length < 121:
            print(f"skipped {row['video']}: {length} frames", flush=True)
            continue
        frames = 161 if length == 161 else 121
        video = clips[0][:frames]
        latent = vae.encode(torch.from_numpy(video).permute(0, 3, 1, 2) / 127.5 - 1)
        if row.get("reference"):
            far = read_image(path / row["reference"], crop=True)
        else:  # a frame from the second half of the clip
            far = video[random.Random(row["video"]).randrange(frames // 2, frames)]
        strip = [cv2.resize(video[t], (832, 480), interpolation=cv2.INTER_AREA) for t in range(0, frames - 1, 16)]
        files = {
            "tensors": tensors_to_bytes({
                "latent": latent.to("cpu", torch.bfloat16).contiguous(),
                "text": text(row["prompt"]).to("cpu", torch.bfloat16).contiguous(),
            }),
            "first.jpg": jpeg(video[0]), "far.jpg": jpeg(far), "align.jpg": jpeg(np.concatenate(strip), 92),
            "json": json.dumps({"name": row["video"], "true_color": bool(row.get("true_color"))}).encode(),
        }
        if kind != "none":
            files["structure.mp4"] = mp4(clips[1][:frames])
        group = f"{frames}/{kind}"
        count = counts[group] = counts.get(group, -1) + 1
        if count % a.shard_size == 0:
            if group in writers:
                writers[group].close()
            shard = a.out / group / f"{part:03d}-{count // a.shard_size:05d}.tar"
            shard.parent.mkdir(parents=True, exist_ok=True)
            writers[group] = tarfile.open(shard, "w")
        for name, data in files.items():
            info = tarfile.TarInfo(f"{part:03d}{count:07d}.{name}")
            info.size = len(data)
            writers[group].addfile(info, io.BytesIO(data))
        print(f"{i + 1}/{len(rows)} {group} {row['video']}", flush=True)
    for writer in writers.values():
        writer.close()


if __name__ == "__main__":
    main()
