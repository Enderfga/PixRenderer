# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""The ComfyUI nodes, as far as they go without a running ComfyUI."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def nodes():
    """Loaded like ComfyUI does it: the repository is a package with a name of its own."""
    spec = importlib.util.spec_from_file_location(
        "a_node_pack", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    pack = importlib.util.module_from_spec(spec)
    sys.modules["a_node_pack"] = pack
    spec.loader.exec_module(pack)
    yield importlib.import_module("a_node_pack.comfyui.nodes")
    for name in [n for n in sys.modules if n.split(".")[0] == "a_node_pack"]:
        del sys.modules[name]


def test_images_become_24_fps(nodes):
    images = torch.zeros(10, 70, 128, 3) + torch.arange(10).view(-1, 1, 1, 1) / 10
    video = SimpleNamespace(
        get_stream_source=lambda: None, get_components=lambda: SimpleNamespace(images=images, frame_rate=12)
    )
    frames = nodes.read(video, crop=False, max_frames=None)
    assert frames.shape == (19, 704, 1280, 3) and frames.dtype == np.uint8
    assert frames[0].max() == 0 and frames[-1].min() == round(0.9 * 255)
    assert len(nodes.read(video, crop=True, max_frames=7)) == 7


@pytest.mark.parametrize("path", sorted((ROOT / "comfyui" / "workflows").glob("*.json")), ids=lambda p: p.stem)
def test_workflows_match_the_nodes(nodes, path):
    for node in json.loads(path.read_text())["nodes"]:
        kind = nodes.NODE_CLASS_MAPPINGS.get(node["type"])
        if kind is None:
            continue
        inputs = {k: v for group in kind.INPUT_TYPES().values() for k, v in group.items()}
        sockets = ("PIXRENDERER", "VIDEO", "IMAGE")
        assert [i["name"] for i in node["inputs"]] == [k for k, v in inputs.items() if v[0] in sockets]
        widgets = [v for v in inputs.values() if v[0] not in sockets]
        seeds = sum(v[1].get("control_after_generate", False) for v in widgets if len(v) > 1)
        assert len(node["widgets_values"]) == len(widgets) + seeds
