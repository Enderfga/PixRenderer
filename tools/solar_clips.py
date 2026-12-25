# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Unpack the public data of SolarRenderer into a list of clips for tools.encode_samples.

    hf download Enderfga/SolarRenderer-Data --repo-type dataset --include "train/carla/*" --local-dir solar
    python -m tools.solar_clips --shards solar/train --out clips

The dataset has 57,738 clips from Magpie, CARLA and UnrealZoo, each with a structure video. About half of our training
clips come from it. Its prompts also describe the inputs of another model, and those sentences are taken out here.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from pathlib import Path


def describe(prompt: str) -> str:
    """What the video shows: the summary and the description, without the sentences about the inputs <Video 1>, ..."""
    parts = dict(re.findall(r"(?:^|\n\n)([a-z_]+):\n?(.*?)(?=\n\n[a-z_]+:|\Z)", prompt, re.S))

    def content(text: str) -> str:
        return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if "<Video" not in s)

    summary = re.sub(r"^\s*\[[^\]]*\]\s*", "", parts["summary"])
    details = re.sub(r"\[Shot \d+\]\s*", "", parts["detailed_description"])
    return f"{content(summary)} {content(details)}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, help="stop after this many clips")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    count = 0
    with (a.out / "clips.jsonl").open("w") as listing:
        for shard in sorted(a.shards.rglob("*.tar")):
            folder = a.out / shard.parent.name
            folder.mkdir(exist_ok=True)
            with tarfile.open(shard, "r|") as tar:
                for member in tar:
                    key, kind = member.name.split(".", 1)
                    if kind in ("render.mp4", "condition.mp4"):
                        (folder / member.name).write_bytes(tar.extractfile(member).read())
                    elif kind == "json":  # the last file of a clip
                        meta = json.loads(tar.extractfile(member).read())
                        row = {"video": f"{folder.name}/{key}.render.mp4", "kind": "none"}
                        if (folder / f"{key}.condition.mp4").exists():
                            row |= {"structure": f"{folder.name}/{key}.condition.mp4", "kind": "dense"}
                        listing.write(json.dumps(row | {"prompt": describe(meta["prompt"])}) + "\n")
                        count += 1
                        if count == a.limit:
                            return
            print(f"{shard.name}: {count} clips so far", flush=True)


if __name__ == "__main__":
    main()
