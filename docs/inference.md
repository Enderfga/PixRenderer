# Inference

## Install

```bash
pip install -e .
```

Attention runs on PyTorch's own kernels, so there is no extension to build. Use a recent PyTorch: on a current GPU we
measured the readout and the transformer more than twice as fast on 2.16 as on 2.8. The streaming model fits a GPU with
24 GB of memory. The offline model needs 32 GB.

`PixRenderer.from_pretrained()` downloads two things: our weights, and the text encoder of
[Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). To keep them in folders of your own:

```bash
hf download Enderfga/PixRenderer --include "config.json" --include "streaming/*" --include "encoders/*" --local-dir weights
hf download Wan-AI/Wan2.2-TI2V-5B --include "models_t5*" --include "google/*" --local-dir wan
python scripts/render.py --weights weights --text-encoder wan ...
```

Add `--include "offline/*"` for the offline model and `--include "refiner/*"` for 4K.

## Inputs

| Input | Option | Notes |
|---|---|---|
| Structure video | `--structure` | any length. Brought to 24 fps and to 1280×704. `--crop` cuts the borders instead of stretching |
| Prompt | `--prompt` | text, or a `.txt` file. See [prompts.md](prompts.md) |
| First frame | `--first-frame` | how frame 0 looks. It has to line up with frame 0 of the structure video |
| Reference image | `--reference-image` | shows the look without being a frame of the video. Use it instead of a first frame |

Any structure works: a grey box, a semantic map, depth, a line drawing, a wireframe, a point cloud, object masks with
skeletons, a body mesh, 3D boxes or a stick figure. There is no switch for the type and no fixed palette. When the prompt asks for other colours than the draft has,
strong colours of the draft can still show.

With neither image, the prompt alone decides the look.

The script holds the structure video in memory, about 4 GB for a minute and twice that while it loads. For long videos, feed
a [stream](streaming.md) block by block.

## Adherence strength

`--strength` says how strictly the video follows the structure.

| Strength | What is kept |
|---|---|
| 1 | layout, camera, motion and every fine edge. Use it when the structure is accurate, such as an engine render |
| 0.6 | layout, camera and motion, with fine edges followed less closely |
| 0.25 | the loosest guide seen in training. For skeletons, boxes and stick figures it is 0.35 |

Lower it when the outlines of a rough draft should not be followed exactly.

## Stand-ins for characters

A block, a ball or a stick figure can act for a character. Give the character as the **first frame**, drawn in the pose of
the stand-in: the video keeps the character's own head, body and limbs and takes only the motion. See
[`examples/walk`](../examples/walk).

## The two models

| | Streaming (default) | Offline, `--variant offline` |
|---|---|---|
| Output | 9 frames, then 12 at a time | the whole clip at once |
| A frame can read | the frames before it | all frames |
| Long videos | one continuous stream | windows of 161 frames, blended where they overlap |
| Use it for | interactive use, long videos | the best quality for a short clip |

Each model has its own readout in the weights, because a readout belongs to the transformer it was trained on.

## From Python

```python
from pixrenderer import PixRenderer
from pixrenderer.video import read_image, read_video

renderer = PixRenderer.from_pretrained()                    # or variant="offline"
structure, fps = read_video("structure.mp4", fps=24)        # uint8 [N, 704, 1280, 3]
frames = renderer(structure, prompt="...", first_frame=read_image("first.png"), strength=0.8, seed=1)
```

`renderer.iterate(...)` takes the same arguments and yields the frames as they are ready.

A seed gives the same video on the same GPU model. Another GPU model draws other noise from the same seed.

## 4K

`--upscale` adds a second pass. When the render is done, a refiner enlarges it three times and draws the fine detail. This
command also writes `render_4k.mp4`, at 3840×2112:

```bash
python scripts/render.py --structure structure.mp4 --prompt "..." --out render.mp4 --upscale
```

From Python it takes any finished clip:

```python
from pixrenderer import Refiner
from pixrenderer.video import VideoWriter, read_video

refiner = Refiner.from_pretrained()
clip, fps = read_video("render.mp4")
with VideoWriter("render_4k.mp4", fps) as video:
    for frames in refiner(clip):                            # up to 21 frames, then 8 at a time
        video.write(frames)
```

The refiner is a separate network of 3.2 GB. It is the frame encoder and the one-step transformer of
[FlashVSR-v1.1](https://github.com/OpenImagingLab/FlashVSR), with a readout like that of the renderer in the place of its
decoder. The readout has a tenth of the parameters of the decoder.

The refiner keeps a history of the clip, which takes 36 GB. It stays on the GPU if that has 52 GB free. Otherwise it moves
to main memory, so a GPU with 24 GB is enough next to 36 GB of main memory, and the pass takes longer.
`Refiner.from_pretrained(offload=...)` sets this by hand. The second pass is slower than the render, and it begins by
compiling its attention, which takes some seconds.
