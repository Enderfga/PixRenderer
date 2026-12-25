# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The body-shape benchmark: a character on a proxy with other proportions. Whose body does the video show?

    python eval/body_shape.py detect --data body_shape --videos renders/body_shape/seed1 --out scores/mine/seed1.json.gz
    python eval/body_shape.py table --data body_shape scores/mine scores/edenlive_streaming ...

`detect` finds the person in every fourth frame of the 256 videos, which are called `<id>.mp4` after cases.jsonl.
`table` compares methods, each given by a folder with one file per seed, on the seeds that all of them have. A frame
counts when it is valid for every method, so a row depends on the others.

  ratio_error  how far the body height in heads is from that of the character image, as |log|
  identity     how similar the person looks to the character image, by DINOv3 features
  person       share of the frames with exactly one person
  limb         correlation of the limb directions with those of the proxy, around their mean
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HEIGHT, WIDTH = 704, 1280
FRAMES = range(4, 121, 4)
ENCODER = ("VAST-AI/EdenLive", "vision-encoder/backbone")  # DINOv3 ViT-L/16
CROP = 336
METRICS = ("ratio_error", "identity", "person", "limb")

NOSE, EYES, BODY, CHIN = 0, (1, 2), slice(5, 17), 17
PARTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
BODY_JOINTS = [f"{side}_{part}" for part in PARTS for side in ("left", "right")]
LIMBS = (0, 1, 2, 3, 6, 7, 8, 9)  # the upper joint of every limb, the lower one is two further
CONFIDENT = 0.3
FACING = 0.7  # cosine between the heading of the proxy and the camera, to measure the head only from the front


# Detection


def crop(image: np.ndarray, box: list[float]) -> np.ndarray:
    """The person of a BGR image on a grey square, RGB, without changing its proportions."""
    import cv2

    left, top, right, bottom = box
    scale = CROP / (1.08 * max(bottom - top, right - left, 1))
    move = np.array([[scale, 0, (CROP - scale * (left + right)) / 2], [0, scale, (CROP - scale * (top + bottom)) / 2]])
    return cv2.warpAffine(image, move, (CROP, CROP), flags=cv2.INTER_LINEAR, borderValue=(128,) * 3)[:, :, ::-1]


class Looks:
    """DINOv3 features of people."""

    def __init__(self):
        import torch
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(ENCODER[0], subfolder=ENCODER[1], dtype=torch.bfloat16).eval().cuda()

    def __call__(self, people: list[np.ndarray]):
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(np.stack(people)).permute(0, 3, 1, 2).cuda().float() / 255
            mean, std = x.new_tensor([0.485, 0.456, 0.406]), x.new_tensor([0.229, 0.224, 0.225])
            x = (x - mean[:, None, None]) / std[:, None, None]
            return torch.nn.functional.normalize(self.model(x.bfloat16()).last_hidden_state[:, 0].float(), dim=-1)


def detect(data: Path, videos: Path, out: Path) -> None:
    import cv2

    from eval.pose import PoseDetector

    pose, looks, characters, found = PoseDetector(), Looks(), {}, {}
    rows = [json.loads(line) for line in (data / "cases.jsonl").read_text().splitlines()]
    for i, row in enumerate(rows):
        name = row["character"]
        if name not in characters:
            image = cv2.resize(cv2.imread(str(data / name)), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
            person = pose(image)
            characters[name] = person, looks([crop(image, person["box"])])[0]
        character, look = characters[name]
        path = videos / f"{row['id']}.mp4"
        if not path.exists():
            raise FileNotFoundError(path)
        capture, images = cv2.VideoCapture(str(path)), {}
        for t in range(FRAMES[-1] + 1):
            ok, image = capture.read()
            if not ok or image.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"{path} needs {FRAMES[-1] + 1} frames of {WIDTH} x {HEIGHT}")
            if t in FRAMES:
                images[t] = image
        frames = [pose(image) for image in images.values()]
        alone = [(f, image) for f, image in zip(frames, images.values(), strict=True) if f["count"] == 1]
        if alone:
            similar = looks([crop(m, f["box"]) for f, m in alone]) @ look
            for (f, _), value in zip(alone, similar.tolist(), strict=True):
                f["similarity"] = value
        found[row["id"]] = {"character": character, "frames": frames}
        print(f"\r{i + 1}/{len(rows)}", end="", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps(found, separators=(",", ":")).encode(), mtime=0))
    print(f"\nwrote {out}")


# Scores


def height_in_heads(person: dict) -> float:
    """Body height divided by head height, or nan if it cannot be measured."""
    if person["count"] != 1:
        return math.nan
    left, top, right, bottom = person["box"]
    joints = person["joints"]
    inside = left >= 1 and top >= 1 and right <= WIDTH - 1 and bottom <= HEIGHT - 1
    if not inside or bottom - top < 64 or min(joints[j][2] for j in (NOSE, *EYES, CHIN)) < CONFIDENT:
        return math.nan
    nose, chin = joints[NOSE][1], joints[CHIN][1]
    return (bottom - top) / (chin - top) if top < nose < chin < bottom and chin > top + 1 else math.nan


def score(clips: list[dict], proxy: list[dict]) -> dict[str, np.ndarray]:
    """Scores of one case for every method, or nan where too few frames are valid for all of them."""
    count = len(clips)
    frames = [clip["frames"] for clip in clips]
    one = np.array([[f["count"] == 1 for f in clip] for clip in frames])
    shared = one.all(0)
    result = {name: np.full(count, np.nan) for name in METRICS}
    result["person"] = one.mean(1)

    if shared.sum() >= 3:
        similarity = np.array([[f.get("similarity", math.nan) for f in clip] for clip in frames])
        result["identity"] = similarity[:, shared].mean(1)

    front = np.array([math.cos(proxy[t]["angle"] - proxy[t]["azimuth"]) >= FACING for t in FRAMES])
    ratio = np.array([[height_in_heads(f) for f in clip] for clip in frames])
    target = np.array([[height_in_heads(clip["character"])] for clip in clips])
    valid = front & np.isfinite(ratio).all(0)
    if valid.sum() >= 3:
        result["ratio_error"] = np.abs(np.log(ratio / target))[:, valid].mean(1)

    joints = np.array([[f["joints"][BODY] if f["count"] == 1 else [[0, 0, 0]] * 12 for f in clip] for clip in frames])
    seen = joints[..., 2].min(0) >= CONFIDENT
    truth = np.array([[proxy[t]["xy"][name] for name in BODY_JOINTS] for t in FRAMES])
    points = np.concatenate([truth[None], joints[..., :2]])
    directions = []
    for upper in LIMBS:
        limb = points[:, :, upper + 2] - points[:, :, upper]
        length = np.linalg.norm(limb, axis=2)
        valid = shared & seen[:, upper] & seen[:, upper + 2] & (length.min(0) >= 4)
        if valid.sum() >= 8:
            unit = limb[:, valid] / length[:, valid, None]
            directions.append(unit - unit.mean(1, keepdims=True))
    if len(directions) >= 4:
        moves = np.concatenate(directions, 1)
        energy = (moves**2).sum((1, 2))
        if energy[0] >= 1e-4 * moves.shape[1] and energy[1:].min() > 1e-10:
            result["limb"] = (moves[1:] * moves[0]).sum((1, 2)) / np.sqrt(energy[0] * energy[1:])
    return result


def table(data: Path, methods: list[Path]) -> None:
    rows = [json.loads(line) for line in (data / "cases.jsonl").read_text().splitlines()]
    proxies = {row["proxy"]: json.loads((data / row["joints"]).read_text())["poses"] for row in rows}
    names = sorted(set.intersection(*({f.name for f in m.glob("*.json.gz")} for m in methods)))
    if not names:
        raise SystemExit("no seed that all methods have: the files are called seed1.json.gz, seed2.json.gz, ...")
    print("seeds:", ", ".join(name.removesuffix(".json.gz") for name in names))
    seeds = []
    for name in names:
        found = [json.loads(gzip.decompress((m / name).read_bytes())) for m in methods]
        cases = [score([f[row["id"]] for f in found], proxies[row["proxy"]]) for row in rows]
        seeds.append({name: np.array([c[name] for c in cases]) for name in METRICS})
    width = max(len(m.name) for m in methods)
    print(" " * width, *(f"{name:>12s}" for name in METRICS))
    for i, method in enumerate(methods):
        values = [np.mean([np.nanmean(s[name][:, i]) for s in seeds]) for name in METRICS]
        print(f"{method.name:{width}s}", *(f"{v:12.4f}" for v in values))
    clips = [sum(int(np.isfinite(s[name][:, 0]).sum()) for s in seeds) for name in METRICS]
    print("clips".ljust(width), *(f"{n:12d}" for n in clips))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    d = commands.add_parser("detect")
    d.add_argument("--videos", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    t = commands.add_parser("table")
    t.add_argument("methods", type=Path, nargs="+")
    for command in (d, t):
        command.add_argument("--data", type=Path, required=True)
    a = p.parse_args()
    detect(a.data, a.videos, a.out) if a.command == "detect" else table(a.data, a.methods)
