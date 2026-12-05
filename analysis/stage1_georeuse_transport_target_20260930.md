# Stage 1 Runtime: GeoReuse Transport-Target Filter

This report compares three one-trial LIBERO-Spatial task-0 smoke runs: official VLA-Cache, GeoReuse same-token filtering, and the new GeoReuse transport-target filtering mode.

Transport-target filtering is an intermediate bridge, not final transported KV/state reuse. It remaps geometry-approved moved candidates to their current target token ids inside the upstream VLA-Cache pruning interface, while leaving top-attention target patches for recomputation.

Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.

## Smoke Comparison

| method | success | avg step ms | control Hz | primary reuse reported | wrist reuse reported |
|---|---:|---:|---:|---:|---:|
| official VLA-Cache | 1/1 | 363.38 | 22.02 | 31.71% | 32.60% |
| GeoReuse same-token filter | 1/1 | 310.45 | 25.77 | 29.97% | 0.75% |
| GeoReuse transport-target filter | 1/1 | 264.33 | 30.27 | 30.47% | 10.65% |

Timing is smoke-level only. These runs verify behavior and produce implementation evidence; final speed claims need paired multi-task, multi-seed profiling.

## Transport-Target Geometry Accounting

| stream | calls | post-attention candidates | same-token candidates | transport candidates | recompute candidates | allowed target ids | allowed transported ids | attention-blocked targets | moved token_% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | 10 | 89.40 | 85.80 | 0.00 | 3.60 | 85.80 | 0.00 | 0.00 | 0.00% |
| wrist | 10 | 90.60 | 1.80 | 37.90 | 50.90 | 30.00 | 28.20 | 9.70 | 96.25% |

## Reading

- Transport-target mode preserves task success in this smoke run: `1/1`.
- Wrist reported reuse rises from `0.75%` with same-token filtering to `10.65%` with transport-target filtering.
- The wrist stream still exposes more geometry opportunity than the upstream pruning bridge realizes: `37.90` transport candidates/query are traced, `28.20` are allowed after the attention guard, and the final reported wrist reuse is `10.65%`.
- This supports the next deeper implementation: true transported KV/cache-state injection, with explicit source-to-target state movement rather than only target-position pruning.
- Do not present the `264.33 ms` timing as a final speedup claim; it is a one-trial smoke measurement.

## Artifacts

- official run: `artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe`
- same-token GeoReuse run: `artifacts/remote/stage1-georeuse-runtime-mask/with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930`
- transport-target GeoReuse run: `artifacts/remote/stage1-georeuse-transport-target-filter/with-georeuse-transport-target-filter-tasks-0-trials-1-seed-7-20260930`
- machine-readable summary: `analysis/stage1_georeuse_transport_target_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_transport_target_20260930.svg`
