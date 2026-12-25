# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Write the two fixed text embeddings of training: the empty prompt and the negative prompt of Wan2.2.

    python -m tools.encode_text --out data --text-encoder <Wan2.2-TI2V-5B folder>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from pixrenderer.models.text_encoder import TextEncoder
from pixrenderer.pipeline import TEXT_ENCODER, TEXT_FILES, _download

NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--text-encoder", default=TEXT_ENCODER)
    a = p.parse_args()
    folder = _download(a.text_encoder, [TEXT_FILES[0], TEXT_FILES[1] + "/*"])
    encoder = TextEncoder.from_wan(str(folder / TEXT_FILES[0]), str(folder / TEXT_FILES[1]), "cuda")
    a.out.mkdir(parents=True, exist_ok=True)
    for name, prompt in (("empty", ""), ("negative", NEGATIVE)):
        save_file({"text": encoder(prompt).to("cpu", torch.bfloat16).contiguous()}, a.out / f"{name}.safetensors")
