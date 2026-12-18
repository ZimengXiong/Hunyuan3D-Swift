# Multi-view shape generation (Hunyuan3D-2mv turbo)

`Hy3DMLX` runs **Hunyuan3D 2.0 Multi-view Turbo** (`tencent/Hunyuan3D-2mv`, subfolder
`hunyuan3d-dit-v2-mv-turbo`, 1.1B distilled) natively in MLX Swift. It is the official checkpoint
used as-is: no conversion, no Python at runtime, no collage of views into one image.

## Checkpoints

Tencent publishes three multi-view checkpoints of the same 1.1B network (4.9 GB each, no smaller
variant). All three load as-is; the sampler follows each `config.yaml`:

| `--model` | subfolder | guidance | scheduler | default steps |
|---|---|---|---|---|
| `mv` (`mv-turbo`) | `hunyuan3d-dit-v2-mv-turbo` | embedded (distilled) | ConsistencyFlowMatch, pcm 100 | 5 |
| `mv-fast` | `hunyuan3d-dit-v2-mv-fast` | embedded (distilled) | FlowMatchEuler | 30 |
| `mv-std` | `hunyuan3d-dit-v2-mv` | classifier-free (cond + uncond batch) | FlowMatchEuler | 30 |

The schedule is read from the config's scheduler target, not inferred from `guidance_embed`
(mv-fast is guidance-distilled but flow-match).

Measured on the M2 16 GB, front + left + back, seed 12345, octree 256, default steps (low-memory
mode was switched on automatically for fast and standard):

| model | denoise | total | MLX peak | side IoU vs left view | Chamfer vs turbo |
|---|---|---|---|---|---|
| mv-turbo, 5 steps | 62 s | 98 s | 6.38 GB | 0.875 | |
| mv-fast, 30 steps | 358 s | 396 s | 4.11 GB | 0.835 | 0.010 |
| mv-std, 30 steps (CFG) | 714 s | 752 s | 4.60 GB | 0.777 | 0.013 |

All three give clean meshes (0 non-manifold edges, no NaN) that clearly use the extra views
(front-only: 0.50). On this object the slower checkpoints were not better by these measures, so
turbo is the default; fast and standard are there for objects where turbo's 5 steps lose detail.

## What the model expects

| | |
|---|---|
| Views | any subset of `front`, `left`, `back`, `right` (1 to 4) |
| View index | `front = 0`, `left = 1`, `back = 2`, `right = 3` (official `MVImageProcessorV2.view2idx`) |
| Convention | `left` = the object turned so its **front points to the left of the image** (front rotated 90° clockwise, seen from above), so it shows the object's right flank. `right` is the opposite. |
| Preprocess | each view is cut out, recentred independently (border 0.15, 512 px), then resized to 518 for DINOv2 |
| Conditioning | each view → DINOv2-giant → 1370 tokens × 1536, plus a fixed (not learned) 1-D sin/cos embedding of its view index; views sorted by index and concatenated on the token axis → `[1, V·1370, 1536]`. Unconditional branch = zeros of the same length |
| DiT / VAE | identical architecture to 2.0-turbo (16 double + 32 single blocks, guidance embedding, 3072 latents, scale factor 0.9990943), ConsistencyFlowMatch, 5 steps by default |

The checkpoint has 1649 fp16 tensors (conditioner 727, DiT 656, VAE 266) and **no view-embedding
tensors**: the view embedding is computed (`ViewEmbedding.sincos`), exactly as
`get_1d_sincos_pos_embed_from_grid(1536, arange(4))` does in float64.

## API

```swift
let gen = try ShapeGenerator(weightsURL: mvDir.appendingPathComponent("model.fp16.safetensors"),
                             lowMemory: true)          // optional
precondition(gen.isMultiView)                          // config.yaml: DinoImageEncoderMV
let mesh = try gen.generate(views: [
    ViewImage(slot: .front, image: frontCG),
    ViewImage(slot: .left,  image: leftCG),
    ViewImage(slot: .back,  image: backCG),
], steps: 5, guidance: 5, seed: 0, resolution: 256, octree: true,
   isCancelled: { cancelled }, onPreview: { _ in }, onProgress: { p in print(p.stage, p.fraction) })
print(gen.lastRunStats)   // per-stage seconds, cond tokens, MLX peak bytes, vertex/face count
```

* `generate(image:)` on a multi-view model treats the image as the front view (single-view use).
* Views are encoded one at a time (`DINOv2.encodeViews`), with `eval` + `clearCache` between views,
  so conditioning memory does not grow with the number of views.
* `lowMemory: true` drops the 2.3 GB image encoder after conditioning (reloaded lazily on the next
  run) and decodes the SDF in smaller chunks.
* `quantize: 8 | 4` packs the DiT and DINO linears one tensor at a time while loading.
* `ImageSheet` splits one image holding several views (`2x2`, `1x4`, `4x1`), reads labels with Apple
  Vision OCR (`front`, `back`, `left side`, `rear`, ...), and removes labels, margins and the
  background per cell. A cell without a readable label is never assigned by position: the
  caller must give an order.
* `MemoryBudget` estimates a run's need against what macOS can give right now, and
  `MemoryPressureWatcher` reports `warning` / `critical` system memory pressure.

## CLI (`hy3d shape`) for agents

Build with Xcode so MLX's Metal kernels are bundled (`swift build` alone has no metallib):

```sh
xcodebuild -scheme hy3d -configuration Release -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath .xcbuild build
HY3D=.xcbuild/Build/Products/Release/hy3d
```

```sh
# single image (any shape model; --model mv uses the multi-view model with the image as front)
$HY3D shape photo.png -o out.glb --model mv --json

# explicit views (1-4); missing views are fine
$HY3D shape --front f.png --left l.png --back b.png -o out.glb --model mv --seed 7 --json
$HY3D shape --views front=f.png,right=r.png -o out.stl --model mv --json

# image sheet: auto layout + OCR labels
$HY3D shape --sheet sheet.png -o out.glb --model mv --save-views ./views --json
# unlabeled sheet: give the order of the cells (reading order), "-" skips a cell
$HY3D shape --sheet strip.png --layout 1x4 --order front,left,back,right -o out.glb --model mv --json
$HY3D split-sheet sheet.png -o ./views --json        # only split, to check the crops

# memory / quality knobs
#   --steps N (1...200; default depends on the checkpoint: 5 mv-turbo, 8 2.0-turbo, 30 flow-match) --octree N (64...1024 SDF grid, default 256)
#   --guidance F (> 0, default 5) --seed N (>= 0, default 0)
#   --low-memory  --no-auto-low-memory  --quantize 0|4|8 (default 0 = fp16)
#   --format glb|obj|stl|ply
```

`--model mv|large|small|auto` finds weights installed by Modelr (`$HY3D_MODELS_DIR`, then
`~/Library/Application Support/Modelr-Dev/models`, then `.../Modelr/models`); `--weights <dir>`
points at any checkpoint directory (`model.fp16.safetensors` + `config.yaml`). An unknown
`--model`, an unknown flag, a bad `--layout`, or an out-of-range numeric flag is a usage error
(exit `2`); an installed model folder that is not a valid shape checkpoint fails at load with
exit `3`.

With `--json`, stdout carries one JSON object per line and nothing else:

```json
{"event":"loading","message":"loading shape-mv-turbo","multiview":true,"low_memory":false,"quantize":0,"weights":"…"}
{"event":"loaded","message":"loaded in 0.0s  steps=5 …","steps":5,"views":["front","left","back"]}
{"event":"progress","stage":"Conditioning 3 views","fraction":0.05}
{"event":"progress","stage":"Denoising","fraction":0.4}
{"event":"result","output":"/abs/out.glb","format":"glb","vertices":137820,"faces":275624,
 "views":["front","left","back"],"multiview":true,"low_memory":false,"seed":12345,"steps":5,
 "stats":{"conditioning_s":6.1,"denoise_s":61.7,"decode_s":29.3,"total_s":97.6,"peak_mlx_bytes":6381871864,…},
 "coordinate_system":"glTF Y-up (Blender's glTF importer converts to Z-up)"}
{"event":"error","code":"sheet_order_needed","message":"Couldn't detect view labels for every cell … Pass an explicit order, e.g. --order front,left,back,right"}
```

`info` events keep their own event name (`loading`, `loaded`, `low_memory_enabled`, `view_saved`);
`message` carries the human-readable text. Error codes: `invalid_arguments`, `invalid_input`,
`image_unreadable`, `weights_missing`, `model_load_failed`, `model_incompatible`,
`insufficient_memory`, `memory_pressure`, `sheet_order_needed`, `sheet_split_failed`,
`generation_failed`, `write_failed`.

Exit codes: `0` ok, `1` failed (generation or output write), `2` usage (bad arguments, unknown
flag, a value option missing its value, unknown `--model`, out-of-range number, bad `--layout`,
a view given more than once), `3` weights missing or checkpoint
load failure, `4` bad input (unreadable image, sheet needs `--order`),
`5` not enough memory / critical memory pressure, `130` cancelled (SIGINT/SIGTERM; a cancel
during generation leaves no partial output file, while a cancel after the mesh is complete is
ignored and the output is kept). Every error under `shape` and `split-sheet` emits one
`{"event":"error","code":…,"message":…}` line with `--json`. The first SIGINT/SIGTERM cancels
cooperatively; a second one emits `{"event":"cancelled","reason":…}` and exits `130` immediately.

Example for a Blender MCP agent: run `hy3d shape … --json`, read the `result` line, then import
`output` with `bpy.ops.import_scene.gltf(filepath=…)` (the glTF importer converts Y-up to Z-up).
The mesh is untextured, sized to about a unit cube; scale it in Blender for printing.

## Validation (Mac mini M2, 16 GB)

Reference: the official PyTorch modules (`hy3dgen/shapegen/models/conditioner.py`,
`preprocessors.py`, `hunyuan3ddit.py` from Tencent's repo, loaded by file path with a strict
state-dict load) dumped by `parity/dump_mv_fixture.py`; compared by `hy3d parity-mv`.

| check | fp32 | fp16 |
|---|---|---|
| view embedding | cos 1.0, max abs 0 | |
| conditioning, 3 views, official pixels `[1, 4110, 1536]` | cos 0.9999999 (max abs 6.6e-4) | cos 0.9999942 |
| conditioning with the Swift preprocessing | cos 0.9877 (pixels 0.9994) | |
| DiT forward, same inputs | cos 1.0000000 (max abs 2.4e-4) | cos 0.9999954 |

The remaining gap with Swift preprocessing comes from resampling (CoreGraphics vs OpenCV
`INTER_AREA` / PIL bicubic), not from the model.

End-to-end runs, same object (Tencent example 1), seed 12345, 5 steps, octree 256. The right view
is the left view mirrored (synthetic), so 4-view numbers measure cost, not extra information.
Run with `parity/mv_validation.sh`, scored with `parity/eval_views.py`:

| views | cond tokens | total | denoise | decode | MLX peak | process peak footprint | side IoU vs left view |
|---|---|---|---|---|---|---|---|
| front (low-memory, auto) | 1370 | 65 s | 32 s | 31 s | 3.95 GB | 4.14 GB | **0.50** |
| front + back | 2740 | 78 s | 45 s | 29 s | 6.37 GB | 6.53 GB | 0.51 |
| front + left + back | 4110 | 98 s | 62 s | 29 s | 6.38 GB | 6.55 GB | **0.875** |
| all 4 | 5480 | 118 s | 80 s | 29 s | 6.39 GB | 6.56 GB | 0.84 |
| all 4, `--low-memory` | 5480 | 122 s | 81 s | 32 s | 4.12 GB | 4.28 GB | identical mesh |
| all 4, `--quantize 8` | 5480 | 118 s | | | 4.33 GB | 4.49 GB | 0.86 (Chamfer vs fp16 0.008) |
| all 4, `--quantize 4` | 5480 | 119 s | | | 3.21 GB | 3.37 GB | 0.82 (Chamfer vs fp16 0.009) |
| 2x2 labeled sheet (OCR → 4 views) | 5480 | 121 s | 81 s | 31 s | 6.39 GB | 6.56 GB | |

* **The extra views are used:** the side silhouette of the mesh matches the supplied left view
  with IoU 0.875 when the left view is given, against 0.50 when the model only sees the front.
  The front silhouette stays at 0.87 to 0.88 in every run. Chamfer distance (unit bbox) front-only
  vs 3 views: 0.034; 3 views vs 4 views: 0.009.
* Every mesh: 0 non-manifold edges, at most 26 boundary edges, no NaN, about 270k faces.
* `--low-memory` gives the same mesh (same seed) with 35% less peak memory and about 3% more time.
* 8-bit and 4-bit weights change the mesh by about as much as two fp16 runs with different view
  sets (Chamfer ≤ 0.009) and cut peak memory to 4.5 / 3.4 GB. (Before packing tensors one at a
  time during load, 8-bit peaked at 6.9 GB because the fp16 copy was still alive.)
* The view tag matters: the same side image tagged `left` vs `front` gives meshes 0.026 apart
  (about 3× the run-to-run differences above).
* Cancel (SIGINT during denoising): exit 130, `{"event":"cancelled"}`, no output file.
* Denoising cost grows with the number of tokens (about 16 s per added view at 5 steps); decode
  does not depend on views.

## Limitations

* Shape only. Texturing a multi-view mesh with the paint pipeline uses one reference image (the
  front view); there is no multi-view texture model here.
* Always include a **front** view. Without one, the model does not reliably put a lone side view
  on the side axis (side IoU 0.56 for a left view alone vs 0.875 with front + left + back).
* The model needs views of one object, under the official orientation convention above. A
  mislabeled left/right is partly absorbed when front/back views pin the orientation (a swap
  changed the mesh by only 0.0096 Chamfer in our test), so label mistakes may go unnoticed.
* Swift preprocessing resamples with CoreGraphics; conditioning differs from the Python pipeline
  by cos 0.988. Meshes are close but not bit-identical to the official pipeline's.
* OCR understands English view words (`front`, `back`/`rear`, `left`, `right`, `side` + direction).
  Other languages or icons need `--order` (CLI) or manual assignment (app).
* Weights are under the Tencent Hunyuan Community License (non-commercial, territory limits);
  check it before using outputs commercially.
