# Stage 1 Task-9 Failure Diagnostic

This diagnostic segments the full-suite GeoReuse traces back into individual LIBERO-Spatial episodes.

Key reading: task `9` is the only failing task, and it also has the highest wrist-stream GeoReuse reuse rate plus the longest episodes. The shared failure across transport-target and KV-pruning modes points to the reuse/target-filter policy rather than raw KV relocation.

## Wrist Stream By Task

| mode | task | success | steps | reuse rate | same-token | transport | recompute | moved-token rate | mean disp px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GeoReuse transport-target mask | 0 | 3/3 | 11.0 | 43.6% | 1.8 | 37.9 | 50.9 | 96.2% | 45.8 |
| GeoReuse transport-target mask | 1 | 3/3 | 14.0 | 54.1% | 3.6 | 46.4 | 41.9 | 95.7% | 45.7 |
| GeoReuse transport-target mask | 2 | 3/3 | 13.0 | 46.6% | 1.1 | 40.0 | 46.5 | 97.2% | 39.9 |
| GeoReuse transport-target mask | 3 | 3/3 | 11.0 | 53.5% | 0.9 | 48.8 | 42.8 | 98.5% | 44.6 |
| GeoReuse transport-target mask | 4 | 3/3 | 16.0 | 44.5% | 2.5 | 37.0 | 49.1 | 93.8% | 41.2 |
| GeoReuse transport-target mask | 5 | 3/3 | 12.0 | 50.1% | 3.8 | 44.5 | 45.9 | 95.1% | 47.7 |
| GeoReuse transport-target mask | 6 | 3/3 | 14.0 | 55.8% | 5.0 | 48.2 | 41.3 | 94.4% | 40.9 |
| GeoReuse transport-target mask | 7 | 3/3 | 15.0 | 57.5% | 9.3 | 42.5 | 37.6 | 89.5% | 42.2 |
| GeoReuse transport-target mask | 8 | 3/3 | 14.0 | 52.9% | 2.9 | 48.5 | 45.2 | 95.2% | 43.7 |
| GeoReuse transport-target mask | 9 ** | 0/3 | 28.0 | 64.1% | 11.7 | 47.7 | 33.4 | 87.7% | 32.0 |
| GeoReuse KV pruning-aware | 0 | 3/3 | 10.0 | 45.9% | 2.2 | 40.4 | 49.3 | 95.9% | 47.4 |
| GeoReuse KV pruning-aware | 1 | 3/3 | 14.0 | 55.6% | 3.1 | 47.7 | 40.3 | 96.1% | 45.5 |
| GeoReuse KV pruning-aware | 2 | 3/3 | 13.0 | 46.3% | 1.0 | 39.3 | 46.8 | 97.4% | 40.0 |
| GeoReuse KV pruning-aware | 3 | 3/3 | 11.0 | 51.3% | 0.6 | 46.7 | 44.2 | 99.0% | 45.1 |
| GeoReuse KV pruning-aware | 4 | 3/3 | 16.0 | 45.2% | 2.9 | 36.1 | 47.3 | 93.7% | 41.2 |
| GeoReuse KV pruning-aware | 5 | 3/3 | 12.0 | 51.2% | 3.6 | 45.5 | 45.5 | 95.4% | 47.4 |
| GeoReuse KV pruning-aware | 6 | 3/3 | 14.0 | 57.6% | 6.3 | 48.5 | 38.8 | 94.0% | 40.5 |
| GeoReuse KV pruning-aware | 7 | 3/3 | 15.0 | 53.4% | 7.6 | 39.8 | 40.7 | 89.9% | 42.5 |
| GeoReuse KV pruning-aware | 8 | 3/3 | 14.0 | 52.9% | 2.5 | 46.7 | 43.5 | 95.3% | 43.8 |
| GeoReuse KV pruning-aware | 9 ** | 0/3 | 28.0 | 64.0% | 14.7 | 45.3 | 33.2 | 85.7% | 31.5 |

## Diagnosis

- Task `9` fails for both GeoReuse modes and succeeds for official VLA-Cache.
- Task `9` has much longer rollouts: about `28` policy queries versus roughly `11-16` for the successful tasks.
- Task `9` has the highest wrist GeoReuse reuse rate: about `64%`, with elevated same-token wrist reuse and lower recompute.
- KV-pruning and transport-target modes have nearly identical task-9 geometry statistics, so the KV transport operation itself is unlikely to be the primary fault.
- Next ablation: run task `9` with `same-token-filter` only. If it recovers success, the moved-target transport policy is the culprit. If it still fails, add a broader uncertainty fallback to official VLA-Cache for high-risk wrist queries.

## Artifacts

- machine-readable summary: `analysis/stage1_task9_failure_diagnostic_20261001.json`
- visual summary: `artifacts/visual_proofs/stage1_task9_failure_diagnostic_20261001.svg`
