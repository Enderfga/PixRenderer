# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Pair every character with every stand-in video, 8 x 32 = 256 cases.

    python body_shape/cases.py --out body_shape_data

The folder needs `characters/A.png` to `H.png` next to the output of render.py. The prompt describes the action and the
camera only. The look and the build of the character are in its image and nowhere else.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from render import BUILDS, CAMERAS, MOTIONS

ACTIONS = {
    "walk": "walks forward along a curved path", "run": "runs forward along a curved path",
    "pivot": "turns around in a full circle", "jump": "jumps twice and lands on both feet",
}
SHOTS = {"fixed": "Static camera.", "follow": "The camera tracks the motion."}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    rows = []
    for character, build, motion, camera in product("ABCDEFGH", BUILDS, MOTIONS, CAMERAS):
        proxy = f"{build}-{motion}-{camera}"
        rows.append({
            "id": f"{character}-{proxy}", "character": f"characters/{character}.png", "proxy": f"proxies/{proxy}.mp4",
            "joints": f"joints/{proxy}.json", "prompt": f"The person {ACTIONS[motion]}. {SHOTS[camera]}",
            "shape": build, "motion": motion, "camera": camera,
        })
    rows.sort(key=lambda row: row["id"])
    (out / "cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
