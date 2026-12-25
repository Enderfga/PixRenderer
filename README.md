<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/lockup-dark.svg"><img src="assets/lockup.svg" width="420" alt="PixRenderer"></picture></p>

<h1 align="center">PixRenderer: VAE-Free Streaming<br>Generative Reference Rendering</h1>

<p align="center">
  🌐 <a href="https://enderfga.cn/PixRenderer">Project Page</a> •
  💻 <a href="https://github.com/Enderfga/PixRenderer">Code</a> •
  📄 <a href="https://arxiv.org/abs/2612.41443">Paper</a> •
  🤗 <a href="https://huggingface.co/Enderfga/PixRenderer">Weights</a> •
  🤗 <a href="https://huggingface.co/datasets/Enderfga/PixRenderer-Data">Data</a>
</p>

This is the `data` branch of **PixRenderer**: the code that made the
[body-shape benchmark](https://huggingface.co/datasets/Enderfga/PixRenderer-Data). Training and inference are on `main`,
the project page on `page`.

<p align="center"><img src="assets/body_shape.webp" width="100%" alt="Six characters run like four stand-ins of other proportions and keep their own"></p>

## The body-shape benchmark

A draft often animates a stand-in: a mannequin of blocks, spheres or sticks. The finished video should have the motion of
the stand-in and the body of the character. The benchmark measures both. It pairs 8 characters with 32 stand-in videos of
four builds, four motions and two cameras, 256 cases in all.

The stand-ins are drawn with [three.js](https://threejs.org), which also gives the true joints of every frame:

```bash
pip install playwright imageio-ffmpeg && playwright install chromium
npm pack three && tar xf three-*.tgz

python body_shape/render.py --three package/build --out body_shape_data    # 32 videos and their joints
python body_shape/cases.py --out body_shape_data                           # the list of 256 cases
```

The cases point to eight character images. They are in `benchmark/body_shape/characters` of the
[dataset](https://huggingface.co/datasets/Enderfga/PixRenderer-Data). Copy that folder into `body_shape_data`.

`body_shape/figure.js` holds the four builds and four motions. For a stand-in of your own, add its measures to `BUILDS`
there and its name to `BUILDS` in `render.py`.

The scorer is [`eval/body_shape.py`](https://github.com/Enderfga/PixRenderer/blob/main/eval/body_shape.py) on `main`.

## Training data

PixRenderer is trained on the corpus of our earlier work. The code that renders, checks and captions it is on the
[`data` branch of SolarRenderer](https://github.com/Enderfga/SolarRenderer/tree/data), and 57,738 of its clips are
[public](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data). To train on them, see the
[training guide](https://github.com/Enderfga/PixRenderer/blob/main/docs/training.md).

## Citation

If you use the benchmark or its code in your research, please cite our paper.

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

## License

Code: Apache 2.0. The benchmark: CC BY 4.0.
