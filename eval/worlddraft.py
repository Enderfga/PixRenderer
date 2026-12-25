# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""One row of the WorldDraft table, from the scores that the official evaluator writes for every video.

    python eval/worlddraft.py RUN [RUN ...]

A run is the `--out` folder of WorldDraft's eval.sh, which has a per_video.csv for each of its five judges. Give one run
per seed. The evaluator reports single metrics; Overall combines them as Appendix B.4 of the WorldDraft paper does.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

SCENES = [f"{group}{i:02}" for group in "ABCDEF" for i in range(1, 9)]
CELLS = [f"P{detail}_{prompt}" for detail in range(3) for prompt in ("AN", "AA", "AC")]  # neutral, aligned, conflict
JUDGES = ("qa", "events", "geometry", "camera", "quality")
CAMERA = ("RotErr_deg_mean", "TransErr_rel_mean")  # errors in their own units. All other metrics are shares.


class Scores:
    def __init__(self, run: Path):
        self.values = {}
        for judge in JUDGES:
            with (run / judge / "per_video.csv").open(encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    if row["status"] == "complete":
                        self.values[row["case"], row["cell"], row["metric"]] = float(row["value"])

    def __call__(self, metric: str, cells: list[str] = CELLS) -> dict[str, float]:
        """The mean of every cell, over the scenes that have a score in all of them."""
        scenes = [s for s in SCENES if all((s, c, metric) in self.values for c in cells)]
        unit = 1 if metric in CAMERA else 100
        return {c: unit * mean(self.values[s, c, metric] for s in scenes) for c in cells}


def row(run: Path) -> dict[str, float]:
    s = Scores(run)
    count, local, place = s("DF_count_global_accuracy"), s("DF_count_local_accuracy"), s("bbox_iou")
    tracks, events, timing = s("track_matched_coverage"), s("ISR"), s("EventTimingCoverage")
    rotation, translation = (s(metric) for metric in CAMERA)
    image, aesthetic = s("image_quality"), s("aesthetic_quality")
    fidelity, prompt = s("RF_total"), s("AP_total")
    leakage = s("SL_color", ["P0_AC", "P1_AC", "P2_AC"])
    world, quality, synergy = {}, {}, {}
    for c in CELLS:
        entities = 0.25 * count[c] + 0.25 * local[c] + 0.5 * place[c]
        motion = 0.25 * tracks[c] + 0.5 * events[c] + 0.25 * timing[c]
        camera = 100 * (1 - 0.5 * (rotation[c] / 180 + translation[c] / 2))
        world[c] = 0.4 * entities + 0.4 * motion + 0.2 * camera
        quality[c] = (image[c] + aesthetic[c]) / 2
        synergy[c] = world[c] ** 0.4 * fidelity[c] ** 0.2 * prompt[c] ** 0.3 * quality[c] ** 0.1
    gain = 50 + sum(x["P2_AN"] - x["P0_AN"] for x in (world, fidelity, prompt)) / 6
    penalty = fidelity["P1_AA"] - fidelity["P1_AC"]
    robustness = (fidelity["P1_AC"] + prompt["P1_AC"] + 100 - max(penalty, 0) + 100 - leakage["P1_AC"]) / 4
    return {
        "Overall": 0.5 * mean(synergy.values()) + 0.25 * gain + 0.25 * robustness,
        "WP": mean(world.values()), "RF": mean(fidelity.values()), "VQ": mean(quality.values()),
        "AP": mean(prompt.values()), "CP": penalty, "SL": leakage["P1_AC"], "SL P2": leakage["P2_AC"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    runs = p.parse_args().runs
    rows = [row(run) for run in runs]
    rows.append({name: mean(r[name] for r in rows) for name in rows[0]})
    print(" " * 12, *(f"{name:>8s}" for name in rows[0]))
    for name, r in zip([run.name for run in runs] + ["mean"], rows, strict=True):
        print(f"{name:12s}", *(f"{v:8.2f}" for v in r.values()))
