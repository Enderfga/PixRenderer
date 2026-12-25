# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""One row of the PROWBench table, from the results of the official evaluator.

    python eval/prowbench.py RUN [RUN ...]

A run is a folder with the work folder of every subset: `verified_ff_40/table.json` and so on, and for `multi4` its
`multiview_table.json` and `mv/summary.json`. Give one run per seed. The evaluator reports single metrics. Overall
follows the leaderboard on the project page of PROWBench: every metric is mapped to 0-100, averaged within its category,
and the categories count equally.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

SUBSETS = ("long_horizon", "verified_ff_40", "gunfight", "multi4", "unverified_ff_90")
# MEt3R compares pairs of views and has no value in the other two scenes, where some views do not overlap.
UNDEFINED = ("multi4-002-jungle-opposing-pairs", "multi4-021-transit-crossroads")

# The categories, with the names that the evaluator gives the metrics
CLIP = {
    "entity": ("iou", "cerr"), "logic": ("interaction", "align", "gisr", "glra"), "camera": ("rot", "trans", "cammc"),
    "quality": ("imaging", "aesthetic"), "temporal": ("warp", "msmooth"), "text": ("clip",),
}
LONG = {
    "entity": ("iou", "cerr"), "logic": ("isr", "lra", "gisr", "glra"), "memory": ("reappear_iou", "state_persist"),
    "camera": ("rot_deg", "trans", "cammc"),
}
VIEWS = {
    "entity": ("IoU", "CenterErr", "MissRate"), "logic": ("ISR", "LRA", "gISR", "gLRA"),
    "appearance": ("compliance", "consistency", "met3r"), "camera": ("RotErr_deg", "TransErr", "CamMC"),
}


def points(metric: str, value: float) -> float:
    """A metric on a scale of 0 to 100, where more is better."""
    if metric in ("cerr", "CenterErr", "trans", "TransErr", "cammc", "CamMC"):
        value = 100 / (1 + value)
    elif metric in ("rot", "rot_deg", "RotErr_deg"):
        value = 100 / (1 + math.radians(value))
    elif metric == "MissRate":
        value = 100 * (1 - value)
    elif metric == "met3r":
        value = 100 * (1 - value / 2)
    elif metric == "warp":
        value = 100 * (1 - math.sqrt(value / 1000))
    elif metric not in ("imaging", "clip"):  # these two are out of 100 already, the others are shares
        value = 100 * value
    return min(100.0, max(0.0, value))


def read(run: Path, subset: str) -> tuple[dict, dict[str, float]]:
    folder = run / subset
    if subset == "multi4":
        views = json.loads((folder / "multiview_table.json").read_text())["per_scene"]
        looks = json.loads((folder / "mv" / "summary.json").read_text())
        scenes = [s for s in views if s not in UNDEFINED]
        names = [m for group, metrics in VIEWS.items() if group != "appearance" for m in metrics]
        values = {m: mean(views[s][m] for s in scenes) for m in names}
        values |= {m: mean(looks[m]["scene_scores"][s] for s in scenes) for m in ("compliance", "consistency")}
        values["met3r"] = mean(looks["met3r"]["per_scene"][s] for s in scenes)
        return VIEWS, values
    table = json.loads((folder / "table.json").read_text())
    if subset == "long_horizon":
        return LONG, table
    return CLIP, {metric: cell["mean"] for metric, cell in next(iter(table.values())).items()}


def overall(run: Path, subset: str) -> float:
    categories, values = read(run, subset)
    return mean(mean(points(m, values[m]) for m in metrics) for metrics in categories.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    runs = p.parse_args().runs
    subsets = [s for s in SUBSETS if (runs[0] / s).is_dir()]
    rows = [[overall(run, s) for s in subsets] for run in runs]
    rows.append([mean(column) for column in zip(*rows, strict=True)])
    print(" " * 12, *(f"{s:>16s}" for s in subsets))
    for name, row in zip([run.name for run in runs] + ["mean"], rows, strict=True):
        print(f"{name:12s}", *(f"{v:16.2f}" for v in row))
