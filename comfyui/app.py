# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The PixRenderer page, served by a running ComfyUI at http://<comfyui>/api/pixrenderer.

It builds the graph of the files in workflows/, puts it into ComfyUI's queue and plays the frames while they are being
rendered. The models, the memory and the queue are ComfyUI's.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import folder_paths
from aiohttp import web
from server import PromptServer

from .nodes import TEXT_ENCODER, WEIGHTS

HERE = Path(__file__).resolve().parent
WEB, EXAMPLES = HERE / "web", HERE.parent / "examples"
INPUTS = "pixrenderer"  # the folder in ComfyUI/input for what the page uploads
SEEDS = {"coast": 13, "walk": 2}


def examples() -> dict[str, dict]:
    """Every look in examples/<motion>/: a first frame and a prompt for the structure video of its folder."""
    found = {}
    for image in sorted(EXAMPLES.glob("*/*.jpg")):
        structure, prompt = image.with_name("structure.mp4"), image.with_suffix(".txt")
        if structure.exists() and prompt.exists():
            motion = image.parent.name
            found[f"{motion}-{image.stem}"] = {
                "title": f"{motion.capitalize()}, {image.stem}", "seed": SEEDS.get(motion, 0),
                "prompt": prompt.read_text().strip(), "structure": structure, "first": image,
            }
    return found


def graph(
    structure: str, prompt: str, first: str | None = None, reference: str | None = None, variant: str = "streaming",
    strength: float = 1.0, seed: int = 0, fast: bool = False, upscale: bool = False,
) -> dict:
    """A render as ComfyUI's queue takes it."""
    nodes = {
        "1": {"class_type": "PixRendererLoader", "inputs": {
            "variant": variant, "weights": WEIGHTS, "text_encoder": TEXT_ENCODER}},
        "2": {"class_type": "LoadVideo", "inputs": {"file": structure}},
        "4": {"class_type": "PixRendererRender", "inputs": {
            "renderer": ["1", 0], "structure": ["2", 0], "prompt": prompt, "strength": strength, "seed": seed,
            "fast": fast and variant == "streaming", "fit": "crop", "max_frames": 0}},
        "5": {"class_type": "SaveVideo", "inputs": {
            "video": ["4", 0], "filename_prefix": "PixRenderer/render", "format": "auto", "codec": "auto"}},
    }
    if first or reference:
        nodes["3"] = {"class_type": "LoadImage", "inputs": {"image": first or reference}}
        nodes["4"]["inputs"]["first_frame" if first else "reference_image"] = ["3", 0]
    if upscale:
        nodes["6"] = {"class_type": "PixRendererUpscale", "inputs": {
            "video": ["4", 0], "weights": WEIGHTS, "memory": "auto", "seed": 0}}
        nodes["7"] = {"class_type": "SaveVideo", "inputs": {
            "video": ["6", 0], "filename_prefix": "PixRenderer/render_4k", "format": "auto", "codec": "auto"}}
    return nodes


routes = PromptServer.instance.routes  # ComfyUI serves them under /api


@routes.get("/pixrenderer")
async def page(request):
    return web.FileResponse(WEB / "index.html")


@routes.get("/pixrenderer/static/{file}")
async def static(request):
    path = WEB / Path(request.match_info["file"]).name
    if not path.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(path)


@routes.get("/pixrenderer/examples")
async def list_examples(request):
    return web.json_response([{"id": k, "title": e["title"]} for k, e in examples().items()])


def _example(request) -> dict:
    example = examples().get(request.match_info["name"])
    if example is None:
        raise web.HTTPNotFound()
    return example


@routes.get("/pixrenderer/examples/{name}/{part}")
async def example_file(request):
    example, part = _example(request), request.match_info["part"]
    if part not in ("structure", "first"):
        raise web.HTTPNotFound()
    return web.FileResponse(example[part])


@routes.post("/pixrenderer/examples/{name}")
async def use_example(request):
    """Copy an example into ComfyUI's input folder, where the load nodes look for files."""
    example, name = _example(request), request.match_info["name"]
    folder = Path(folder_paths.get_input_directory()) / INPUTS
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for part in ("structure", "first"):
        files[part] = f"{INPUTS}/{name}-{part}{example[part].suffix}"
        shutil.copyfile(example[part], folder.parent / files[part])
    return web.json_response({**files, "prompt": example["prompt"], "seed": example["seed"]})


@routes.post("/pixrenderer/graph")
async def build(request):
    options = await request.json()
    try:
        return web.json_response({"prompt": graph(**options)})
    except TypeError as error:
        return web.json_response({"error": str(error)}, status=400)
