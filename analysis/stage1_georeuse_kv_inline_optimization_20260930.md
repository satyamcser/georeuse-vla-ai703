# Stage 1 Runtime: Inline KV Transport Optimization

This report records the first overhead optimization for explicit GeoReuse KV transport.

The optimized mode stages KV moves during the existing VLA-Cache selection pass and applies them at `predict_action`, avoiding the duplicate selection work used by the first KV-transport implementation.

Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.

## Smoke Comparison

| method | success | avg step ms | control Hz | primary reuse reported | wrist reuse reported |
|---|---:|---:|---:|---:|---:|
| official VLA-Cache | 1/1 | 363.38 | 22.02 | 31.71% | 32.60% |
| GeoReuse transport-target mask | 1/1 | 264.33 | 30.27 | 30.47% | 10.65% |
| GeoReuse KV transport, precompute | 1/1 | 833.14 | 9.60 | 29.96% | 11.21% |
| GeoReuse KV transport, inline | 1/1 | 402.65 | 19.87 | 29.96% | 11.21% |

## Optimization Result

- Step time drops from `833.14 ms` to `402.65 ms`, a reduction of `430.49 ms` or `51.67%` versus the precompute KV mode.
- Speedup versus the precompute KV mode: `2.07x`.
- Task success and reported reuse are unchanged: `1/1` success, primary `29.96%`, wrist `11.21%`.
- KV trace equivalence: both modes apply `29.67` moves/query across `32` layers with cache sequence length `605`.

| KV mode | records | mean requested moves | mean applied moves | layers touched | cache seq length |
|---|---:|---:|---:|---:|---:|
| precompute | 9 | 29.67 | 29.67 | 32 | 605 |
| inline | 9 | 29.67 | 29.67 | 32 | 605 |

## Reading

- The duplicate-selection overhead is largely removed.
- The remaining overhead is now mostly true cache movement and tracing, plus still-unoptimized Python wrapping.
- The next optimization target is layer-copy cost: reduce 32 independent index-copy operations, minimize synchronization, and eventually move transport into the model/cache update path.
- Timing is still one-trial smoke evidence, not a final speedup claim.

## Artifacts

- inline KV run: `artifacts/remote/stage1-georeuse-kv-transport-inline-filter/with-georeuse-kv-transport-inline-filter-tasks-0-trials-1-seed-7-20260930`
- machine-readable summary: `analysis/stage1_georeuse_kv_inline_optimization_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_kv_inline_optimization_20260930.svg`
