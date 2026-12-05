# Stage 1 Full LIBERO-Spatial GeoReuse Comparison

This report scales Stage 1 from the 3-task subset to the full 10-task LIBERO-Spatial suite.

Scope: LIBERO-Spatial tasks `0..9`, seeds `7,11,13`, one trial per task/seed/mode. No GPU training was launched.

Important timing note: official VLA-Cache is uninstrumented, while GeoReuse modes include geometry tracing and runtime intervention overhead. Treat timing as engineering evidence, not a final optimized speed claim.

## Aggregate Results

| method | success | mean step ms | step ms std | mean Hz | primary reuse | wrist reuse |
|---|---:|---:|---:|---:|---:|---:|
| Official VLA-Cache | 30/30 | 207.44 | 33.43 | 39.45 | 32.59% | 33.79% |
| GeoReuse transport-target mask | 27/30 | 204.57 | 36.60 | 40.19 | 31.09% | 13.53% |
| GeoReuse KV pruning-aware | 27/30 | 213.60 | 32.30 | 38.26 | 30.90% | 13.40% |

## Failure Pattern

| method | seed | task | task name |
|---|---:|---:|---|
| GeoReuse transport-target mask | 7 | 9 | black bowl on wooden cabinet -> plate |
| GeoReuse transport-target mask | 11 | 9 | black bowl on wooden cabinet -> plate |
| GeoReuse transport-target mask | 13 | 9 | black bowl on wooden cabinet -> plate |
| GeoReuse KV pruning-aware | 7 | 9 | black bowl on wooden cabinet -> plate |
| GeoReuse KV pruning-aware | 11 | 9 | black bowl on wooden cabinet -> plate |
| GeoReuse KV pruning-aware | 13 | 9 | black bowl on wooden cabinet -> plate |

## Per-Task Success

| task | task name | official | transport-target | KV pruning-aware |
|---:|---|---:|---:|---:|
| 0 | black bowl between plate and ramekin -> plate | 3/3 | 3/3 | 3/3 |
| 1 | black bowl next to ramekin -> plate | 3/3 | 3/3 | 3/3 |
| 2 | black bowl from table center -> plate | 3/3 | 3/3 | 3/3 |
| 3 | black bowl on cookie box -> plate | 3/3 | 3/3 | 3/3 |
| 4 | black bowl in top drawer -> plate | 3/3 | 3/3 | 3/3 |
| 5 | black bowl on ramekin -> plate | 3/3 | 3/3 | 3/3 |
| 6 | black bowl next to cookie box -> plate | 3/3 | 3/3 | 3/3 |
| 7 | black bowl on stove -> plate | 3/3 | 3/3 | 3/3 |
| 8 | black bowl next to plate -> plate | 3/3 | 3/3 | 3/3 |
| 9 | black bowl on wooden cabinet -> plate | 3/3 | 0/3 | 0/3 |

## KV Transport Audit

- KV transport records: `411`
- Mean requested/applied moves per cached query: `32.77` / `32.77`
- Mean start layer: `2`
- Mean copied layers: `30`
- Cache sequence length: `602`

## Geometry Summary

| mode | stream | records | post-attn candidates | same-token | transport | recompute | reuse rate | transport rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GeoReuse transport-target mask | primary | 414 | 89.09 | 85.58 | 0.00 | 3.51 | 96.10% | 0.00% |
| GeoReuse transport-target mask | wrist | 414 | 91.92 | 5.20 | 44.44 | 42.28 | 53.65% | 48.27% |
| GeoReuse KV pruning-aware | primary | 411 | 89.02 | 85.20 | 0.00 | 3.82 | 95.77% | 0.00% |
| GeoReuse KV pruning-aware | wrist | 411 | 91.12 | 5.71 | 43.68 | 41.73 | 53.70% | 47.85% |

## Reading

- Official VLA-Cache reached `30/30`; both GeoReuse variants reached `27/30`.
- Every GeoReuse failure is task `9`, the wooden-cabinet spatial variant, across all three seeds.
- Transport-target and KV pruning-aware have the same success profile, which points at the geometry target-filter/reuse policy rather than the explicit KV copy as the likely cause.
- The KV path is nevertheless functional at full-suite scale: it performs real source-to-target cache relocation from layer `2` through the final 30 layers.
- Next action should be a task-9 failure analysis with paired official/GeoReuse traces, then a safety fallback or target-filter refinement that preserves tasks `0..8` while recovering task `9`.

## Artifacts

- local run mirror: `artifacts/remote/stage1-georeuse-multitask-comparison`
- machine-readable summary: `analysis/stage1_georeuse_full_suite_comparison_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_full_suite_comparison_20260930.svg`
