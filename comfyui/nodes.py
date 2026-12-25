# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""PixRenderer nodes for ComfyUI.

They run this repository's own renderer, because ComfyUI has no model like it. Videos pass between the nodes as files,
so a long clip does not have to fit into memory as images. ComfyUI decides when the weights are on the GPU, as it does
for its own models.
"""

from __future__ import annotations

import importlib
import os

import numpy as np
import torch

# what the loader starts with. A folder that already has the files can be named here
WEIGHTS = os.environ.get("PIXRENDERER_WEIGHTS", "Enderfga/PixRenderer")
TEXT_ENCODER = os.environ.get("PIXRENDERER_TEXT_ENCODER", "Wan-AI/Wan2.2-TI2V-5B")
FPS = 24
PREVIEW_SIZE = 640
# what rendering needs besides the weights, in bytes
WORKSPACE = {"streaming": 13 * 2**30, "offline": 22 * 2**30, "refiner": 12 * 2**30}


def package(name: str):
    """A module of the pixrenderer package in this repository, whether or not it is installed."""
    return importlib.import_module(f"..pixrenderer.{name}", __package__)


class PixRendererWeights(torch.nn.ModuleDict):
    """The name that ComfyUI prints when it loads them."""


class Managed:
    """Weights that ComfyUI moves to the GPU when a node needs them, and off it when something else does."""

    def __init__(self, workspace: int, **modules: torch.nn.Module):
        import comfy.model_management as management
        from comfy.model_patcher import ModelPatcher

        self.workspace = workspace
        self.patcher = ModelPatcher(
            PixRendererWeights(modules), management.get_torch_device(), management.unet_offload_device()
        )

    def load(self) -> None:
        import comfy.model_management as management

        management.load_models_gpu([self.patcher], memory_required=self.workspace, force_full_load=True)


class Progress:
    """The progress bar of a node, with the frames as they are rendered."""

    def __init__(self, total: int):
        from comfy.utils import ProgressBar

        self.total, self.done, self.bar = total, 0, ProgressBar(total)

    def show(self, frames: np.ndarray) -> None:
        """Count the frames and send each to the browser. Raises an exception when the user has pressed stop."""
        from PIL import Image

        for frame in frames:
            self.done += 1
            small = Image.fromarray(frame).resize((PREVIEW_SIZE, PREVIEW_SIZE * frame.shape[0] // frame.shape[1]))
            self.bar.update_absolute(self.done, self.total, ("JPEG", small, PREVIEW_SIZE))


def to_image(image: torch.Tensor | None, crop: bool) -> np.ndarray | None:
    """The first picture of a ComfyUI IMAGE as uint8 [704, 1280, 3]."""
    if image is None:
        return None
    pixels = image[0, :, :, :3].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    return package("video").fit(np.ascontiguousarray(pixels), crop)


def read(video, crop: bool, max_frames: int | None) -> np.ndarray:
    """A ComfyUI VIDEO as uint8 [N, 704, 1280, 3] at 24 frames per second."""
    source = video.get_stream_source()
    trimmed = any(getattr(video, "get_active_trim_window", lambda: (0, 0))())
    cropped = getattr(video, "get_active_crop_rect", lambda: None)() is not None
    if isinstance(source, str) and not trimmed and not cropped:
        return package("video").read_video(source, max_frames, crop, fps=FPS)[0]
    parts = video.get_components()  # images made in ComfyUI, or a part of a file
    step, count = float(parts.frame_rate) / FPS, len(parts.images)
    picks = [i for i in (round(k * step) for k in range(int(count / step) + 1)) if i < count][:max_frames]
    return np.stack([to_image(parts.images[i : i + 1], crop) for i in picks])


def temporary(name: str) -> str:
    """A new file in ComfyUI's temporary folder."""
    import folder_paths

    folder = folder_paths.get_temp_directory()
    path, name, counter, *_ = folder_paths.get_save_image_path(name, folder)
    return os.path.join(path, f"{name}_{counter:05}_.mp4")


def as_video(path: str):
    from comfy_api.latest import InputImpl

    return InputImpl.VideoFromFile(path)


class PixRendererLoader:
    """Loads the renderer. The files come from the Hugging Face Hub on first use, or from local folders."""

    CATEGORY, FUNCTION = "PixRenderer", "load"
    RETURN_TYPES, RETURN_NAMES = ("PIXRENDERER",), ("renderer",)
    DESCRIPTION = "Loads the renderer. The first use downloads our weights and the text encoder of Wan2.2-TI2V-5B."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "variant": (["streaming", "offline"], {
                    "tooltip": "streaming renders 12 frames at a time, at any length. offline renders all frames of a "
                    "short clip together, for higher quality, and needs more memory."}),
                "weights": ("STRING", {"default": WEIGHTS, "tooltip": "a Hugging Face repository or a local folder"}),
                "text_encoder": ("STRING", {
                    "default": TEXT_ENCODER, "tooltip": "a Hugging Face repository or a local folder"}),
            }
        }

    def load(self, variant, weights, text_encoder):
        weights, text_encoder = weights.strip() or WEIGHTS, text_encoder.strip() or TEXT_ENCODER
        renderer = package("pipeline").PixRenderer.from_pretrained(weights, variant, text_encoder, device="cpu")
        managed = Managed(
            WORKSPACE[variant],
            transformer=renderer.transformer,
            structure_encoder=renderer.structure_encoder,
            appearance_encoder=renderer.appearance_encoder,
            readout=renderer.readout,
        )
        return ({"renderer": renderer, "managed": managed},)


class PixRendererRender:
    """Renders a structure video."""

    CATEGORY, FUNCTION = "PixRenderer", "render"
    RETURN_TYPES, RETURN_NAMES = ("VIDEO",), ("video",)
    DESCRIPTION = "Renders a structure video. The look comes from the prompt and a first frame or a reference image."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "renderer": ("PIXRENDERER",),
                "structure": ("VIDEO", {
                    "tooltip": "any structure: grey box, semantic map, depth, drawing, skeletons, body mesh. It is "
                    "brought to 24 fps and 1280x704. Make one from images with Create Video."}),
                "prompt": ("STRING", {"multiline": True, "tooltip": "describes the finished video"}),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.25, "max": 1.0, "step": 0.05,
                    "tooltip": "how strictly the video follows the structure"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1, "control_after_generate": True}),
                "fast": ("BOOLEAN", {
                    "default": False, "tooltip": "three steps instead of four after the first block (streaming only)"}),
                "fit": (["stretch", "crop"], {"tooltip": "how inputs of another shape are brought to 1280x704"}),
                "max_frames": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "tooltip": "render only the start. 0 renders everything"}),
            },
            "optional": {
                "first_frame": ("IMAGE", {
                    "tooltip": "how frame 0 looks. It has to line up with frame 0 of the structure video"}),
                "reference_image": ("IMAGE", {
                    "tooltip": "shows the look without being a frame. Use it instead of a first frame"}),
            },
        }

    def render(
        self, renderer, structure, prompt, strength, seed, fast, fit, max_frames, first_frame=None, reference_image=None
    ):
        model, crop = renderer["renderer"], fit == "crop"
        frames = read(structure, crop, max_frames or None)
        options = {"prompt": prompt.strip(), "strength": strength, "seed": seed}
        if first_frame is not None:
            options["first_frame"] = to_image(first_frame, crop)
        if reference_image is not None:
            options["reference_image"] = to_image(reference_image, crop)
        if fast:
            if model.config["mode"] != "streaming":
                raise ValueError("fast works with the streaming variant only")
            options["fast"] = True
        renderer["managed"].load()
        path, progress = temporary("pixrenderer"), Progress(len(frames))
        with package("video").VideoWriter(path, FPS, crf=12) as video:
            for part in model.iterate(frames, **options):
                video.write(part)
                progress.show(part)
        return (as_video(path),)


class PixRendererUpscale:
    """Takes a finished video to 4K."""

    CATEGORY, FUNCTION = "PixRenderer", "upscale"
    RETURN_TYPES, RETURN_NAMES = ("VIDEO",), ("video",)
    DESCRIPTION = "Enlarges a finished video to 3840x2112 and draws the fine detail."

    def __init__(self):
        self.loaded: tuple | None = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "weights": ("STRING", {"default": WEIGHTS, "tooltip": "a Hugging Face repository or a local folder"}),
                "memory": (["auto", "save GPU memory"], {
                    "tooltip": "With less than 52 GB free on the GPU, auto keeps 36 GB of the clip's history in main "
                    "memory. The other choice always does."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1, "control_after_generate": True}),
            }
        }

    def upscale(self, video, weights, memory, seed):
        import comfy.model_management as management

        weights = weights.strip() or WEIGHTS
        if self.loaded is None or self.loaded[0] != weights:
            self.loaded = None
            refiner = package("refiner").Refiner.from_pretrained(weights, device="cpu")
            self.loaded = (weights, refiner, Managed(WORKSPACE["refiner"], refiner=refiner.model))
        _, refiner, managed = self.loaded
        frames = read(video, False, None)
        managed.load()
        history = 40 * 2**30
        refiner.offload = memory != "auto" or management.get_free_memory() < history + WORKSPACE["refiner"]
        path, progress = temporary("pixrenderer_4k"), Progress(len(frames))
        with package("video").VideoWriter(path, FPS) as out:
            for part in refiner(frames, seed):
                out.write(part)
                progress.show(part)
        return (as_video(path),)


NODE_CLASS_MAPPINGS = {
    "PixRendererLoader": PixRendererLoader,
    "PixRendererRender": PixRendererRender,
    "PixRendererUpscale": PixRendererUpscale,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PixRendererLoader": "PixRenderer Loader",
    "PixRendererRender": "PixRenderer Render",
    "PixRendererUpscale": "PixRenderer 4K",
}
