# Stage 1 Multi-Task GeoReuse Comparison

This report scales the optimized Stage 1 runtime beyond a single smoke episode.

Scope: LIBERO-Spatial tasks `0,1,2`, seeds `7,11,13`, one trial per task/seed/mode. No GPU training was launched.

Important timing note: official VLA-Cache is uninstrumented, while GeoReuse modes include geometry tracing and runtime intervention overhead. Treat timing as subset evidence, not a final speed claim.

## Aggregate Results

| method | success | mean step ms | step ms std | mean Hz | primary reuse | wrist reuse |
|---|---:|---:|---:|---:|---:|---:|
| Official VLA-Cache | 9/9 | 219.07 | 66.19 | 39.38 | 31.96% | 33.47% |
| GeoReuse transport-target mask | 9/9 | 206.89 | 38.55 | 40.01 | 30.95% | 11.62% |
| GeoReuse KV pruning-aware | 9/9 | 235.77 | 67.78 | 36.75 | 30.62% | 11.74% |

## KV Transport Audit

- KV transport records: `102`
- Mean requested/applied moves per cached query: `30.82` / `30.82`
- Mean start layer: `2`
- Mean copied layers: `30`
- Cache sequence length: `602`

## Geometry Summary

| mode | stream | records | post-attn candidates | same-token | transport | recompute | reuse rate | transport rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GeoReuse transport-target mask | primary | 105 | 89.17 | 86.17 | 0.00 | 3.00 | 96.66% | 0.00% |
| GeoReuse transport-target mask | wrist | 105 | 90.06 | 2.23 | 41.77 | 46.06 | 48.56% | 46.33% |
| GeoReuse KV pruning-aware | primary | 102 | 88.68 | 85.53 | 0.00 | 3.15 | 96.48% | 0.00% |
| GeoReuse KV pruning-aware | wrist | 102 | 89.91 | 2.12 | 42.82 | 44.97 | 49.77% | 47.67% |

## Reading

- All three methods reached `9/9` successes on this subset.
- GeoReuse pruning-aware KV transport preserved the transport-target success profile while performing real source-to-target K/V relocation from layer `2` onward.
- Wrist reuse is intentionally lower than official VLA-Cache because GeoReuse rejects unsafe same-location reuse and only permits geometry-supported transport targets.
- Compared with the single-task smoke, the optimized KV path remains stable across three tasks and three seeds.
- The next step is to expand to the full LIBERO-Spatial suite and add paired profiling once we further reduce geometry/KV overhead.

## Artifacts

- local run mirror: `artifacts/remote/stage1-georeuse-multitask-comparison`
- machine-readable summary: `analysis/stage1_georeuse_multitask_comparison_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_multitask_comparison_20260930.svg`
