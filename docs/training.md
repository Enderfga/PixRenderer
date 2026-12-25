# Training

Four stages turn Wan2.2-TI2V-5B into the streaming renderer. The offline model branches off after the first one.

| Stage | Script | Starts from | What it adds |
|---|---|---|---|
| 1 | `training.flow` with `stage1.yaml` | Wan2.2-TI2V-5B | structure and appearance in the token sequence, every frame reads all others |
| 2 | `training.flow` with `stage2.yaml` | stage 1 | chunks of three latent frames that read only earlier chunks |
| 3 | `training.fewstep` with `stage3.yaml` | stage 2 | four steps instead of many |
| 3, offline | `training.fewstep` with `stage3_offline.yaml` | stage 1 | the same for the offline model, which ends here |
| 4 | `training.adapt`, then `training.distill` | stages 2 and 3 | clips that the model renders itself, scored by a teacher and a critic |
| Readout | `training.readout` | the streaming model | pixels from hidden states |

You can start from any stage with our weights. [Adapting to your footage](#adapting-to-your-footage) shows how.

## Setup

```bash
pip install -e ".[train]"

# The transformer of Wan2.2-TI2V-5B, which stage 1 starts from, and its text encoder
hf download Wan-AI/Wan2.2-TI2V-5B --include "diffusion_pytorch_model*" --include "models_t5*" --include "google/*" \
    --local-dir weights/wan
# Our encoders, and the checkpoints of the stages if you want to skip some
hf download Enderfga/PixRenderer --include "encoders/*" --include "training/*" --local-dir weights
# The vision encoder of the alignment loss in stages 1 and 2
hf download VAST-AI/EdenLive --include "vision-encoder/*" --local-dir weights
```

The VAE of Wan2.2 is needed to prepare data and to train a readout, and is downloaded on first use.

## Data

The quickest start is the public dataset of [SolarRenderer](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data),
where about half of our training clips come from. Take as many shards as you like and unpack them:

```bash
hf download Enderfga/SolarRenderer-Data --repo-type dataset --include "train/carla/carla-0000*" --local-dir solar
python -m tools.solar_clips --shards solar/train --out clips
```

This writes `clips/clips.jsonl`. For your own footage, write the list yourself, one line per clip:

```json
{"video": "a.mp4", "structure": "a_depth.mp4", "kind": "dense", "prompt": "A rainy harbour street at dusk."}
```

| Field | |
|---|---|
| `video` | brought to 24 fps and cropped to 20:11. It needs 121 frames, and 161 or more give a 161-frame sample |
| `structure` | the same moments as structure, at least as long. Leave it out when `kind` is `none` |
| `kind` | `dense` for whole surfaces (grey boxes, semantic maps, depth), `sparse` for marks on black (skeletons, boxes), `none` |
| `reference` | optional, an image of the same look from outside the clip. By default a later frame of the clip is used |
| `true_color` | optional. Set it when the colours of the structure mean something. Otherwise most clips get a random hue |

Then encode the clips and the two fixed prompts:

```bash
python -m tools.encode_samples --list clips/clips.jsonl --out data --text-encoder weights/wan
python -m tools.encode_text --out data --text-encoder weights/wan
```

This writes tar files to `data/<frames>/<kind>/`. Training draws from every kind and length in the config, so each of
them needs samples. To do without some, leave them out. The public clips are all `dense` and give 121 frames, so with
them alone, add `shares='{dense: 1}' lengths='{121: 1}'` to the commands of stages 1 to 4.

## The stages

A config holds every setting, and `key=value` changes one from the command line.

```bash
torchrun --nproc-per-node 8 -m training.flow training/configs/stage1.yaml
torchrun --nproc-per-node 8 -m training.flow training/configs/stage2.yaml
torchrun --nproc-per-node 8 -m training.fewstep training/configs/stage3.yaml
torchrun --nproc-per-node 8 -m training.adapt training/configs/stage4_adapt.yaml
torchrun --nproc-per-node 8 -m training.distill training/configs/stage4_distill.yaml

# The offline model, from stage 1
torchrun --nproc-per-node 8 -m training.fewstep training/configs/stage3_offline.yaml
```

- **Scale.** Every GPU takes one clip per step, and the parameters are spread over all GPUs. The configs are set for one
  node with eight GPUs.
- **Memory.** On eight GPUs, each one needs up to 62 GB in stage 1, 71 GB in stage 2, 49 GB in stage 3 and 20 GB in
  stage 4.
- **Checkpoints.** A stage saves the averaged weights to `runs/<stage>/step_<n>/`. The next config names the last step.
  Look at rendered clips before you go on, as the losses of stages 3 and 4 say little about quality.
- **Disk.** Every checkpoint is kept: 20 GB each in stage 1, 10 GB in stage 2 and 13 GB in stages 3 and 4. Raise
  `save_every` (a multiple of 4 in stage 3) or delete old ones.

## Adapting to your footage

Start stage 2 from our stage 2 weights and make every stage short. Each command takes what the one before has written:

```bash
S2=runs/stage2/step_000300 S3=runs/stage3/step_000120 T4=runs/stage4_adapt/step_000120

torchrun --nproc-per-node 8 -m training.flow training/configs/stage2.yaml steps=300 warmup=100 warmup_new=80 \
    decay_from=null ema=0.99 weights=weights/training/stage2 \
    structure_encoder=weights/training/stage2/structure_encoder.safetensors
torchrun --nproc-per-node 8 -m training.fewstep training/configs/stage3.yaml steps=120 weights=$S2
torchrun --nproc-per-node 8 -m training.adapt training/configs/stage4_adapt.yaml steps=120 weights=$S2
torchrun --nproc-per-node 8 -m training.distill training/configs/stage4_distill.yaml steps=240 ema=0.99 \
    weights=$S2 student=$S3 teacher=$T4
```

The step counts are a place to start from, not a recipe we have tuned.

## Rendering with your weights

`from_pretrained` reads a folder. Take ours and replace what you trained:

```bash
hf download Enderfga/PixRenderer --include "config.json" --include "encoders/*" --include "streaming/readout.safetensors" \
    --local-dir mine
cp runs/stage4/step_001920/transformer-* mine/streaming/
cp $S2/structure_encoder.safetensors mine/streaming/    # S2=runs/stage2/step_034000 after the full schedule
python scripts/render.py --weights mine ...
```

The structure encoder is trained in stages 1 and 2 only. Always use the one that the transformer was distilled with.

For the offline model, download `offline/*` instead, replace the same files in `mine/offline/` with those of
`runs/stage3_offline` and stage 1, and render with `--variant offline`.

## The readout

A readout belongs to one transformer. After training, ours still gives a good picture. A short run on hidden states of
your transformer makes it fit: render clips of your videos, keep small windows, and train on them. Sharp, high-resolution
videos work best. The tool supports the streaming model.

```bash
python -m tools.capture_readout --list clips/clips.jsonl --weights mine --empty data/empty.safetensors --out windows
torchrun --nproc-per-node 8 -m training.readout training/configs/readout_transfer.yaml \
    data=windows init=mine/streaming/readout.safetensors
cp runs/readout_transfer/readout_002000.safetensors mine/streaming/readout.safetensors
```

`training/configs/readout.yaml` trains a readout from scratch.
