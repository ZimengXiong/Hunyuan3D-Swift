# hunyuan3d-swift
<img width="1200" height="400" alt="image" src="https://github.com/user-attachments/assets/534826fa-0a79-45f0-a5af-8c69a49e1fe9" />

swift and python mlx ports of the hunyuan3d shape and paint pipelines.

the repo has two parts:

- swift package at the root
- python-mlx ports under `python/`

the swift code is checked against python fixtures. the python ports are checked against the original pytorch code.

## this is exciting
| run | config | wall time | peak memory |
|---|---|---:|---:|
| `hy3d shape` (small) | 30-step cfg, octree 256 | 20.9 s | ~5.6 gb |
| `hy3d shape` (large) | 8-step turbo, octree 256 | 22.3 s | ~7.3 gb |
| `hy3d paint` (rgb) | 512 render, 15 steps, +sr | 231 s | ~38 gb |
| `hy3d paint` (pbr) | 512 render, 15 steps, 4096 atlas, +sr | 344 s | ~39 gb |
| `hy3d generate` (small / rgb) | chained | 240 s | ~25 gb |
| `hy3d generate` (large / pbr) | chained | 360 s | ~33 gb |
| `hy3d shape --model mv` (3 views) | 5-step mv-turbo, octree 256, M2 16 gb | 98 s | 6.5 gb (4.3 gb `--low-memory`, 3.4 gb q4) |

multi-view shape (hunyuan3d-2mv turbo: 1-4 tagged views or an image sheet), its parity checks,
the agent-friendly json cli and m2 benchmarks are in [`docs/MULTIVIEW.md`](docs/MULTIVIEW.md).

that's hunyuan3D-shape running in FIVE POINT SIX gigabytes of RAM (thanks to MLX). with a Q8 or Q4, we are easily in mobile territory. now, what would you do with a image to 3d model running on your phone (iPhone 15 onwards)? not sure, but that's really really cool, the first time it has been possible (AFAIK). here's some demos (checkout [Modelr](https://github.com/ZimengXiong/Modelr):

https://github.com/user-attachments/assets/495de7e8-6c76-4b3f-af37-ffa23e0b0a64

https://github.com/user-attachments/assets/7c1f5008-8a68-4e08-b3f6-80864d3c1a00


## package

main products:

- Hy3DMLX for shape generation
- HunyuanPaintMLX for texture generation
- `hy3d` for the command line

main commands:

```bash
swift build -c release
swift run -c release hy3d --help
```

## weights

download model weights into local folders:

```bash
hf download zimengxiong/hunyuan3d-mlx-shape-small --local-dir weights/shape-small
hf download zimengxiong/hunyuan3d-mlx-paint-large --local-dir weights/paint-large
```

the multi-view checkpoints are used as tencent ships them, no conversion:

```bash
hf download tencent/Hunyuan3D-2mv --include "hunyuan3d-dit-v2-mv-turbo/*" --local-dir weights/2mv
```

supported slots (`--model` name in brackets):

- shape small: `hunyuan3d-dit-v2-mini` (`small`)
- shape large: `hunyuan3d-dit-v2-0-turbo` (`large`)
- shape multi-view turbo: `hunyuan3d-dit-v2-mv-turbo` (`mv`), 5 steps, fastest
- shape multi-view fast: `hunyuan3d-dit-v2-mv-fast` (`mv-fast`), 30 steps, more detail
- shape multi-view standard: `hunyuan3d-dit-v2-mv` (`mv-std`), 30 steps with cfg, best and slowest
- paint small: `hunyuan3d-paint-v2-0`
- paint large: `hunyuan3d-paintpbr-v2-1`

`--model` finds weights installed by modelr (`$HY3D_MODELS_DIR`, then `~/Library/Application Support/Modelr/models`); `--weights <dir>` points at any checkpoint folder.

## run

shape plus paint:

```bash
swift run -c release hy3d generate photo.png -o out.glb \
  --shape-weights weights/shape-small \
  --paint-weights weights/paint-large
```

shape only:

```bash
swift run -c release hy3d shape photo.png -o mesh.glb \
  --weights weights/shape-small
```

multi-view shape, 1-4 tagged views:

```bash
swift run -c release hy3d shape --front f.png --left l.png --back b.png -o mesh.glb \
  --weights weights/2mv/hunyuan3d-dit-v2-mv-turbo
```

one image sheet (2x2, 1x4 or 4x1), view order read from ocr labels:

```bash
swift run -c release hy3d shape --sheet sheet.png -o mesh.glb --model mv --json
```

`--json` prints one event per line for agents; flags, exit codes and benchmarks are in [`docs/MULTIVIEW.md`](docs/MULTIVIEW.md).

paint an existing mesh:

```bash
swift run -c release hy3d paint mesh.glb photo.png -o textured.glb \
  --weights weights/paint-large --model pbr
```

## license

swift source is mit. dependencies, model weights, and algorithm ports keep their own licenses.
see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
