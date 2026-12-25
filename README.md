<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="public/brand/lockup-dark.svg"><img src="public/brand/lockup.svg" width="420" alt="PixRenderer"></picture></p>

Source of the [PixRenderer project page](https://enderfga.cn/PixRenderer) (`page` branch). Inference, training and
evaluation are on [`main`](https://github.com/Enderfga/PixRenderer), the code of the body-shape benchmark is on
[`data`](https://github.com/Enderfga/PixRenderer/tree/data).

## Build

```bash
npm ci
hf download Enderfga/PixRenderer-Data --repo-type dataset --include "page/*" --local-dir hf && mv hf/page public/media
npm run dev      # http://localhost:4321/PixRenderer
npm run build    # static site in dist/
```

- Words and numbers: `src/data/` (`paper.json`, `results.json`, `media.json`).
- Videos: the `page/` folder of the [dataset repository](https://huggingface.co/datasets/Enderfga/PixRenderer-Data),
  placed in `public/media` by the deploy workflow.
- Moving pictures: `src/lib/tiles.ts` finishes a picture token by token, and `src/lib/pixel.ts` moves the golden pixel.

## License

Code: Apache 2.0. The typeface is [Figtree](https://github.com/erikdkennedy/figtree) (SIL Open Font License 1.1).
