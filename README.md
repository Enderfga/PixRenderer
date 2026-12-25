<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/lockup-dark.svg"><img src="assets/lockup.svg" width="420" alt="PixRenderer"></picture></p>

<p align="center"><img src="assets/teaser.webp" width="100%" alt="A grey camper van on a grey coast road is finished token by token into a photorealistic one"></p>

<h1 align="center">PixRenderer: VAE-Free Streaming<br>Generative Reference Rendering</h1>

<p align="center">
  🌐 <a href="https://enderfga.cn/PixRenderer">Project Page</a> •
  🎬 <a href="https://enderfga.cn/PixRenderer/#film">Film</a> •
  📄 <a href="https://arxiv.org/abs/2612.41443">Paper</a> •
  🚀 <a href="https://huggingface.co/spaces/Enderfga/PixRenderer">Demo</a> •
  🤗 <a href="https://huggingface.co/Enderfga/PixRenderer">Weights</a> •
  🤗 <a href="https://huggingface.co/datasets/Enderfga/PixRenderer-Data">Data</a> •
  💻 <a href="https://github.com/Enderfga/PixRenderer/tree/data">Data code</a>
</p>

**PixRenderer** turns **any structure video** into finished video while the structure is still arriving: a grey box, a
semantic map, depth, a drawing, a point cloud, skeletons or a body mesh, from a game engine or an agent. A prompt and an optional image decide the look. It is
a 5B model built on **Wan2.2-TI2V-5B** that runs **no VAE** at inference and renders every 12 frames in **four steps**.

## News

- **[2026-12]** Code and weights released.

## Highlights

- 🪶 **No VAE at either end**: a 5.5M encoder reads the structure and a 26.7M readout turns hidden states into pixels.
  Streaming is 2.1× faster with 46% less memory than the same model with a 3D VAE.
- 🌊 **Streaming**: finished frames come out 12 at a time, at a fixed memory size however long the video runs.
- 🧍 **Characters keep their build**: give the character as the first frame, and a block, a ball or a stick figure can
  lend it the motion without reshaping it. The head-to-body ratio error is 61% lower than that of streaming EdenLive,
  also 5B.
- 🎨 **Draft in any colour**: the structure encoder is trained under random hue rotation, so less of the draft's colour
  reaches the video: 39.0% leakage against 44.5% for the same model with a 3D VAE.
- 🎚️ **Adherence strength**: one number sets how closely fine edges are followed, at test time.

## Gallery

**One block figure leads eight characters, and each keeps its own build:**

<p align="center"><img src="assets/gallery/builds.webp" width="100%" alt="One block figure walks, and eight characters of different builds walk with it"></p>

Every clip starts as the structure video, and the render spreads over it from the golden square. The spread is only an
animation:

| Grey box | Semantic map | Line drawing |
|:---:|:---:|:---:|
| <img src="assets/gallery/greybox.webp" width="100%"> | <img src="assets/gallery/semantic.webp" width="100%"> | <img src="assets/gallery/drawing.webp" width="100%"> |
| **Point cloud** | **Skeleton** | **Body mesh** |
| <img src="assets/gallery/points.webp" width="100%"> | <img src="assets/gallery/skeleton.webp" width="100%"> | <img src="assets/gallery/mesh.webp" width="100%"> |

[Tap through seven kinds of structure and their looks](https://enderfga.cn/PixRenderer/#structures) on the project page.

## Quick Start

```bash
git clone https://github.com/Enderfga/PixRenderer && cd PixRenderer
pip install -e .
```

```bash
python scripts/render.py --structure examples/coast/structure.mp4 \
    --first-frame examples/coast/morning.jpg --prompt examples/coast/morning.txt --seed 13 --out render.mp4
```

You need a CUDA GPU with 24 GB of memory, or 32 GB for the offline model. The first run downloads our weights (10 GB) and
the text encoder of Wan2.2-TI2V-5B (11 GB). The example is the [coast road](examples/coast) of the picture above.
`sunset` and `painted` give the same drive two other looks. Add `--upscale` for the 4K version.

In a second example, a figure made of blocks lends its [walk](examples/walk) to a character. `bear` is huge and round,
`robot` is tall and thin:

```bash
python scripts/render.py --structure examples/walk/structure.mp4 \
    --first-frame examples/walk/bear.jpg --prompt examples/walk/bear.txt --seed 2 --out walk.mp4
```

To render while your engine is still running, open a stream and hand it frames as they come:

```python
from pixrenderer import PixRenderer

renderer = PixRenderer.from_pretrained()
stream = renderer.stream(prompt=prompt, first_frame=image)
while running:
    structure = engine.capture(stream.next_frames)  # 9 frames for the first block, then 12 at a time
    show(stream.render(structure))                  # the same number of finished frames
```

The two-GPU engine with 8-bit weights behind the paper's 25.65 FPS is not part of this release yet.

- 🎬 **Inputs, strength and the offline model** ([guide](docs/inference.md)).
- 🌊 **Streaming** ([guide](docs/streaming.md)).
- ✍️ **Prompts and first frames** ([guide](docs/prompts.md)), and a [skill](skills/pixrenderer/SKILL.md) that lets your
  coding agent make them.
- 🏋️ **Training on your own footage**, all stages and the readout ([guide](docs/training.md)).
- 📊 **Evaluation** on three benchmarks, with the scores of eight methods ([guide](eval/README.md)).

## Ways to run

| | For | Start here |
|---|---|---|
| **Demo** | Trying it in the browser, with nothing to install | [Hugging Face Space](https://huggingface.co/spaces/Enderfga/PixRenderer) |
| **Script** | One clip on one GPU | `scripts/render.py` above |
| **ComfyUI** | A browser page and three nodes, no code | [`comfyui/`](comfyui/README.md) |
| **Stream** | Your own engine or app, block by block | [`docs/streaming.md`](docs/streaming.md) |
| **Fast preset** | Three steps per block after the first and a shorter memory | `--fast` |
| **Offline model** | PixRenderer-Bi renders all frames together, for higher quality | `--variant offline` |
| **4K** | A second pass takes the finished clip to 3840×2112 | `--upscale` |

## Citation

If you use PixRenderer in your research, please cite our paper.

```bibtex
@misc{fang2026pixrenderer,
  title  = {PixRenderer: VAE-Free Streaming Generative Reference Rendering},
  author = {Fang, Guian and Lu, Dongyue and Qian, Shengju and
            Chen, Hanlin and Lin, Dixuan and Huang, Junchao and
            Jiang, Lutao and Gu, Yuchao and Wang, Xin and
            Shou, Mike Zheng},
  year   = {2026},
  eprint = {2612.41443},
  archivePrefix = {arXiv}
}
```

## Acknowledgement

PixRenderer builds on [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), distils with
[AnyFlow 2.0](https://github.com/NVlabs/AnyFlow) and continues our earlier work
[SolarRenderer](https://github.com/Enderfga/SolarRenderer). Training aligns features with the
[DINOv3](https://github.com/facebookresearch/dinov3) encoder of [EdenLive](https://huggingface.co/VAST-AI/EdenLive). The
4K refiner is [FlashVSR](https://github.com/OpenImagingLab/FlashVSR) with our readout. We evaluate on
[WorldDraft](https://github.com/KevinHuge/WorldDraft) and [PROWBench](https://github.com/AlayaLab/PROWBench).

## License

Code: Apache 2.0. Weights: Apache 2.0, the license of Wan2.2-TI2V-5B and FlashVSR. The
[model card](https://huggingface.co/Enderfga/PixRenderer) says where the training data comes from.
