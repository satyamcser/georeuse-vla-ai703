# Stage 1 Wrist-Fallback Recovery

This report closes the first task-9 failure loop after the full LIBERO-Spatial comparison.

Scope: LIBERO-Spatial tasks `0..9`, seeds `7,11,13`, one trial per task/seed. No GPU training was launched.

## Result Ladder

| experiment | scope | success | task 9 | mean step ms | primary reuse | wrist reuse |
|---|---|---:|---:|---:|---:|---:|
| Official VLA-Cache | full suite | 30/30 | 3/3 | 207.44 | 32.59% | 33.79% |
| GeoReuse transport-target mask | full suite | 27/30 | 0/3 | 204.57 | 31.09% | 13.53% |
| GeoReuse KV pruning-aware | full suite | 27/30 | 0/3 | 213.60 | 30.90% | 13.40% |
| Same-token-only GeoReuse | task 9 only | 0/3 | 0/3 | 263.98 | 31.78% | 4.63% |
| Primary GeoReuse + wrist fallback | task 9 only | 3/3 | 3/3 | 199.02 | 30.64% | 34.18% |
| Primary GeoReuse + wrist fallback | full suite | 30/30 | 3/3 | 200.53 | 30.84% | 33.83% |

## Per-Task Recovery

| task | task name | original GeoReuse | wrist fallback |
|---:|---|---:|---:|
| 0 | black bowl between plate and ramekin -> plate | 3/3 | 3/3 |
| 1 | black bowl next to ramekin -> plate | 3/3 | 3/3 |
| 2 | black bowl from table center -> plate | 3/3 | 3/3 |
| 3 | black bowl on cookie box -> plate | 3/3 | 3/3 |
| 4 | black bowl in top drawer -> plate | 3/3 | 3/3 |
| 5 | black bowl on ramekin -> plate | 3/3 | 3/3 |
| 6 | black bowl next to cookie box -> plate | 3/3 | 3/3 |
| 7 | black bowl on stove -> plate | 3/3 | 3/3 |
| 8 | black bowl next to plate -> plate | 3/3 | 3/3 |
| 9 ** | black bowl on wooden cabinet -> plate | 0/3 | 3/3 |

## Geometry Check

| run | stream | records | candidates | same-token | transported | recompute | reuse rate |
|---|---|---:|---:|---:|---:|---:|---:|
| same-token task 9 | primary | 81 | 87.22 | 84.37 | 0.00 | 2.85 | 96.75% |
| same-token task 9 | wrist | 81 | 93.11 | 12.30 | 49.04 | 31.78 | 65.43% |
| wrist fallback task 9 | primary | 45 | 88.53 | 83.67 | 0.00 | 4.87 | 94.66% |
| wrist fallback task 9 | wrist | 45 | 93.33 | 2.53 | 48.40 | 42.40 | 55.08% |
| wrist fallback full suite | primary | 375 | 89.10 | 85.29 | 0.00 | 3.81 | 95.77% |
| wrist fallback full suite | wrist | 375 | 93.51 | 4.35 | 46.28 | 42.88 | 54.02% |

## Reading

- Original GeoReuse did not fail broadly; it failed one physical corner case: task `9`, the wooden-cabinet placement variant.
- Same-token-only filtering did not recover task `9` (`0/3`), so the issue is not just moved-token transport.
- Preserving the official wrist-stream VLA-Cache path recovered task `9` (`3/3`) and the full suite (`30/30`).
- The current wrist fallback is diagnostic and safety-oriented. It should become a dynamic per-query risk policy, not a permanent removal of wrist GeoReuse.

## Artifacts

- task-9 ablation mirror: `artifacts/remote/stage1-task9-ablation`
- full-suite recovery mirror: `artifacts/remote/stage1-georeuse-wrist-fallback-fullsuite`
- machine-readable summary: `analysis/stage1_wrist_fallback_recovery_20261001.json`
- visual summary: `artifacts/visual_proofs/stage1_wrist_fallback_recovery_20261001.svg`
