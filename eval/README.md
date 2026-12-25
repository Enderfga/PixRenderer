# Evaluation

| Benchmark | Cases | Data | Scoring |
|---|---|---|---|
| [WorldDraft](https://github.com/KevinHuge/WorldDraft) | 432 | from its authors | official evaluator, then `worlddraft.py` |
| [PROWBench](https://github.com/AlayaLab/PROWBench) | 200 in five subsets | from its authors | official evaluator, then `prowbench.py` |
| Body shape | 256 | `benchmark/body_shape` in our [data](https://huggingface.co/datasets/Enderfga/PixRenderer-Data) | `body_shape.py` |

## From scores to tables

Our dataset has the scores of the eight methods that we ran on all three benchmarks, with three seeds each. This needs no
GPU:

```bash
hf download Enderfga/PixRenderer-Data --repo-type dataset --include "scores/*" --include "benchmark/*" --local-dir data

python eval/worlddraft.py data/scores/worlddraft/pixrenderer/seed{1,2,3}
python eval/prowbench.py data/scores/prowbench/pixrenderer/seed{1,2,3}
python eval/body_shape.py table --data data/benchmark/body_shape \
    data/scores/body_shape/{solarrenderer,edenlive,pixrenderer_bi,solarrenderer_streaming,edenlive_streaming,vae_counterpart,pixrenderer}
```

Rows of other methods in the paper's tables are from the public leaderboards. The last command leaves out `vace_1.3b`: it
shows a single person in 7.7% of the frames, so almost no frame would count for all methods.

## From weights to videos

```bash
hf download KevinHuge/WorldDraft --repo-type dataset --include "drafts/*" --local-dir worlddraft
python eval/render.py worlddraft --data worlddraft --out renders/worlddraft/seed1/pixrenderer --seed 20261201
```

The paper averages the seeds 20261201, 20261202 and 20261203. Finished cases are skipped, so give every seed its own
folder. The other benchmarks are `prowbench/<subset>`, with the folder that PROWBench's `prepare_eval_data.py` writes as
`--data`, and `body_shape`, with `benchmark/body_shape`. `--variant offline` renders with PixRenderer-Bi, and
`--shard 0/8` renders one eighth of the cases.

## From videos to scores

- **WorldDraft.** In a clone of the official code, add `pixrenderer` to `eval/configs/models.yaml` with
  `input_size: [832, 480]` and `transform: none`. Then run
  `bash eval/eval.sh --videos <PixRenderer>/renders/worlddraft/seed1 --models pixrenderer --out <run>` with absolute paths.
  Its last step builds a report that expects more methods and stops with an error if there is only one. The files that
  `worlddraft.py` reads are complete by then.
- **PROWBench.** In a clone of the official code, follow `eval/USAGE.md` for each subset, with the representation `white`.
  `git apply <PixRenderer>/eval/prowbench_judge.patch` lets its judge run on vLLM, which is how we ran it. The model, the
  prompts and greedy decoding stay as they are. Set `PROW_JUDGE_BACKEND=vllm` to use it.
- **Body shape.** `pip install -e ".[eval]"`, then:

  ```bash
  python eval/body_shape.py detect --data data/benchmark/body_shape --videos renders/body_shape/seed1 \
      --out scores/mine/seed1.json.gz
  python eval/body_shape.py table --data data/benchmark/body_shape scores/mine \
      data/scores/body_shape/{edenlive_streaming,pixrenderer}
  ```

  `detect` finds the person in the videos, which are called `<id>.mp4` after `cases.jsonl`. `table` compares methods on
  the seeds that all of them have.

## Protocol

- **Overall scores.** The official evaluators report single metrics. Overall follows Appendix B.4 of the WorldDraft paper
  and the leaderboard on the project page of PROWBench.
- **Frames.** Structure videos are resized to 1280×704 and sampled evenly to 121 frames, or 721 for Long-Horizon.
- **Prompts.** WorldDraft's own, and for PROWBench its scene descriptions, shortened to what the text encoder reads. They
  are in `prowbench_prompts.json`.
- **First frames.** Renderers get one only where the benchmark supplies it, in Verified-FF and Gunfight. Streaming
  EdenLive cannot start without an image. It begins the other PROWBench subsets from a generated first frame, as
  PROWBench asks for such methods, and WorldDraft from an empty one.
- **Multi-View.** Every camera is rendered on its own. The score is the mean over the eight scenes in which all pairs of
  views overlap, since MEt3R is not defined for the other two.
- **Body shape.** A frame counts when it is valid for every method given to `table`, so a row changes with the methods
  next to it. The paper's rows come from the seven methods of the command above.
- **Seeds.** Long-Horizon has ten videos, and one method can move by more than four points between seeds. Compare means.
  The random numbers of PyTorch depend on the model of the GPU, so the same seed gives another clip on another card.
