# PixRenderer in ComfyUI

A page in the browser and three nodes. Load a structure video, add a first frame and a prompt, and watch the video while
it is being rendered.

## Install

Clone this repository into `ComfyUI/custom_nodes` and install it with ComfyUI's Python:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Enderfga/PixRenderer
pip install -e PixRenderer
```

Then restart ComfyUI. The first render downloads our weights (10 GB) and the text encoder of Wan2.2-TI2V-5B (11 GB) from
Hugging Face. To use folders that you have already, set `PIXRENDERER_WEIGHTS` and `PIXRENDERER_TEXT_ENCODER` before you
start ComfyUI, or name them in the loader node.

| | GPU memory |
|---|---|
| Streaming | 24 GB |
| Offline | 32 GB |
| 4K | 24 GB, with 36 GB of main memory |

## The page

Open `http://127.0.0.1:8188/api/pixrenderer`. Pick an example or drop in your own structure video, then press **Render**.
The frames play while they are rendered, 12 at a time. When the video is done, drag the handle to see the structure under
it. Everything runs in your ComfyUI, and the files land in `ComfyUI/output/PixRenderer`.

## Workflows

To work with the nodes, drag a file from [`workflows/`](workflows) into ComfyUI. Both render the
[coast road](../examples/coast). Copy its `structure.mp4` and `morning.jpg` into `ComfyUI/input` first.

| Workflow | |
|---|---|
| `pixrenderer_render.json` | structure video, first frame and prompt to a finished video |
| `pixrenderer_4k.json` | the same, then a second pass to 3840×2112 |

## Nodes

| Node | What it does |
|---|---|
| **PixRenderer Loader** | Loads the `streaming` or the `offline` model |
| **PixRenderer Render** | Renders a structure video with a prompt and either a first frame or a reference image. `strength` says how strictly the structure is followed. `fast` takes three steps instead of four after the first block |
| **PixRenderer 4K** | Takes a finished video to 3840×2112 |

Videos go in and out as ComfyUI's `VIDEO`. If another node gives you the structure as images, such as depth maps, turn them
into a video with **Create Video**. For images out, use **Get Video Components**. Structure videos are brought to 24 fps and
1280×704. See [inference.md](../docs/inference.md) for what a structure video can be, and
[prompts.md](../docs/prompts.md) for prompts and first frames.
