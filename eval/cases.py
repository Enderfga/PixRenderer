# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The cases of every benchmark: structure video, prompt, first frame and number of frames to render."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

PROWBENCH = ("verified_ff_40", "unverified_ff_90", "gunfight", "long_horizon", "multi4")
BENCHMARKS = ("worlddraft", *(f"prowbench/{subset}" for subset in PROWBENCH), "body_shape")
PROMPTS = Path(__file__).with_name("prowbench_prompts.json")


@dataclass(frozen=True)
class Case:
    output: str  # where the official scorer looks for the video, inside the folder of a run
    structure: Path
    prompt: str
    frames: int = 121
    first_frame: Path | None = None


def worlddraft(root: Path) -> Iterator[Case]:
    """`root` is a download of the WorldDraft dataset. 48 scenes with nine cells each, and no first frame."""
    for prompt in sorted(root.glob("drafts/*/target_prompt.txt")):
        scene = prompt.parent
        for video in sorted(scene.glob(f"{scene.name}_*/{scene.name}_*.mp4")):
            cell = video.stem.removeprefix(f"{scene.name}_")
            yield Case(f"{scene.name}/{cell}/output.mp4", video, prompt.read_text(encoding="utf-8").strip())


def prowbench(root: Path, subset: str) -> Iterator[Case]:
    """`root` is what PROWBench's prepare_eval_data.py writes. We render its `white` proxies.

    PROWBench leaves the wording of the prompts to the method. Ours are its scene descriptions, shortened to what the
    text encoder can read.
    """
    folder, prompts = root / subset, json.loads(PROMPTS.read_text())[subset]
    rows = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines() if line.strip()]
    for row in sorted((r for r in rows if r["representation"] == "white"), key=lambda r: (r["episode"], r["camera"])):
        yield Case(
            f"{row['episode']}/{row['camera']}/white/video.mp4",
            folder / row["video"],
            prompts[f"{row['episode']}/{row['camera']}"],
            frames=4 * round(6 * float(row.get("durationSeconds", 5))) + 1,  # 24 frames per second
            first_frame=folder / row["firstFrame"] if row.get("firstFrame") else None,
        )


def body_shape(root: Path) -> Iterator[Case]:
    """`root` is `benchmark/body_shape` of our dataset: 8 characters on 32 proxies of other proportions."""
    for line in (root / "cases.jsonl").read_text().splitlines():
        row = json.loads(line)
        yield Case(f"{row['id']}.mp4", root / row["proxy"], row["prompt"], first_frame=root / row["character"])


def cases(benchmark: str, root: str | Path) -> list[Case]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark}, choose from {', '.join(BENCHMARKS)}")
    name, _, subset = benchmark.partition("/")
    root = Path(root)
    found = list(prowbench(root, subset) if subset else worlddraft(root) if name == "worlddraft" else body_shape(root))
    if not found:
        raise FileNotFoundError(f"no {benchmark} cases in {root}")
    return found
