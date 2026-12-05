# Stage 1 Optimization: Pruning-Layer-Aware KV Transport

This report records a layer-copy optimization for explicit GeoReuse KV transport.

OpenVLA-OFT/VLA-Cache prunes visual tokens beginning at Llama layer `2` (`pruning_loc = [2, 6, 9, 11]`). Layers `0` and `1` recompute current visual tokens before pruning, so copying transported previous-frame K/V states into those layers is wasted. The pruning-aware run starts KV transport at layer `2`.

Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.

## Smoke Comparison

| method | success | avg step ms | control Hz | primary reuse | wrist reuse | KV start layer | KV layers touched |
|---|---:|---:|---:|---:|---:|---:|---:|
| GeoReuse transport-target mask | 1/1 | 264.33 | 30.27 | 30.47% | 10.65% | - | - |
| GeoReuse KV inline, all layers | 1/1 | 402.65 | 19.87 | 29.96% | 11.21% | 0 | 32 |
| GeoReuse KV inline, pruning-aware | 1/1 | 363.07 | 22.03 | 29.96% | 11.21% | 2 | 30 |

## Optimization Result

- Pruning-aware KV transport reduced average step time from `402.65 ms` to `363.07 ms` in this smoke run.
- Absolute reduction: `39.58 ms`; relative reduction: `9.83%`; speedup versus all-layer inline KV: `1.11x`.
- Success and reported reuse are unchanged versus inline KV: `1/1` success, primary `29.96%`, wrist `11.21%`.
- KV work is unchanged in move count (`29.67` applied moves/query) but reduced from `32` copied layers to `30` copied layers.

## Reading

- This confirms the pruning-layer-aware hook is functioning: the trace records `start_layer_idx = 2` and `layer_count = 30`.
- The speed gain is plausible but still one-trial smoke evidence, so we should treat it as a directionally useful optimization rather than a final performance claim.
- Next optimization target: remove remaining Python/cache-copy overhead by batching layer operations or integrating transport deeper into the model cache update path.

## Artifacts

- pruning-aware run: `artifacts/remote/stage1-georeuse-kv-transport-pruning-layer/with-georeuse-kv-transport-pruning-layer-tasks-0-trials-1-seed-7-20260930`
- machine-readable summary: `analysis/stage1_georeuse_kv_pruning_layer_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_kv_pruning_layer_20260930.svg`
