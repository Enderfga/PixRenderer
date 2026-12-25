# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Render the 32 stand-in videos of the body-shape benchmark, with the joints of the figure in every frame.

    npm pack three && tar xf three-*.tgz                      # unpacks to ./package
    python body_shape/render.py --three package/build --out body_shape_data

Writes proxies/<build>-<motion>-<camera>.mp4 and joints/<build>-<motion>-<camera>.json. Needs playwright with Chromium.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from itertools import product
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

BUILDS, MOTIONS, CAMERAS = ("block", "round", "stick", "doll"), ("walk", "run", "pivot", "jump"), ("fixed", "follow")
FRAMES, SITE = 121, "http://figure.local/"


def open_page(browser, three: Path):
    """A page that has loaded figure.js. Its files are served from memory."""
    files = {"figure.js": Path(__file__).with_name("figure.js").read_bytes()}
    files |= {name: (three / name).read_bytes() for name in ("three.module.js", "three.core.js")}
    page = browser.new_page()

    def serve(route):
        name = route.request.url.removeprefix(SITE)
        if name in files:
            route.fulfill(body=files[name], content_type="text/javascript")
        else:
            route.fulfill(body='<script type="module" src="figure.js"></script>', content_type="text/html")

    page.route("**/*", serve)
    page.goto(SITE)
    page.wait_for_function("() => Boolean(window.drawFigure)")
    return page


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--three", type=Path, required=True, help="the build folder of three.js")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--browser", help="path of a Chromium, if it is not playwright's own")
    p.add_argument("--only", help="one video, such as stick-run-follow")
    a = p.parse_args()
    names = ["-".join(parts) for parts in product(BUILDS, MOTIONS, CAMERAS)]
    if a.only not in (None, *names):
        p.error(f"--only takes one of {', '.join(names)}")
    for folder in ("proxies", "joints"):
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    encode = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "image2pipe", "-framerate", "24", "-c:v", "png", "-i", "-",
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=a.browser, args=["--enable-unsafe-swiftshader"])
        page = open_page(browser, a.three)
        for build, motion, camera in product(BUILDS, MOTIONS, CAMERAS):
            name = f"{build}-{motion}-{camera}"
            if a.only not in (None, name):
                continue
            poses = []
            with subprocess.Popen([*encode, str(a.out / "proxies" / f"{name}.mp4")], stdin=subprocess.PIPE) as ffmpeg:
                for frame in range(FRAMES):
                    poses.append(page.evaluate("x => drawFigure(...x)", [build, motion, camera == "follow", frame]))
                    ffmpeg.stdin.write(base64.b64decode(page.evaluate("picture()")))
                ffmpeg.stdin.close()
            (a.out / "joints" / f"{name}.json").write_text(json.dumps({"poses": poses}, separators=(",", ":")))
            print(name, flush=True)
        browser.close()


if __name__ == "__main__":
    main()
