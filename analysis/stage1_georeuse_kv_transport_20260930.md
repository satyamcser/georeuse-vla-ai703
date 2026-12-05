# Stage 1 Runtime: GeoReuse KV Transport

This report records the first runtime that moves previous-frame cached K/V states according to geometry before OpenVLA-OFT reuses them.

Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.

## Smoke Comparison

| method | success | avg step ms | control Hz | primary reuse reported | wrist reuse reported |
|---|---:|---:|---:|---:|---:|
| official VLA-Cache | 1/1 | 363.38 | 22.02 | 31.71% | 32.60% |
| GeoReuse same-token filter | 1/1 | 310.45 | 25.77 | 29.97% | 0.75% |
| GeoReuse transport-target filter | 1/1 | 264.33 | 30.27 | 30.47% | 10.65% |
| GeoReuse KV-transport target filter | 1/1 | 833.14 | 9.60 | 29.96% | 11.21% |

The KV-transport smoke preserves task success and applies real cache movement, but the naïve Python-side implementation is slow. Treat timing here as overhead diagnosis, not final performance.

## KV Transport Accounting

| stream | calls | post-attention candidates | same-token candidates | geometry transport candidates | recompute candidates | moved token_% |
|---|---:|---:|---:|---:|---:|---:|
| primary | 9 | 89.00 | 85.22 | 0.00 | 3.78 | 0.00% |
| wrist | 9 | 92.00 | 2.22 | 40.44 | 49.33 | 95.93% |

| KV trace records | mean requested moves | mean applied moves | min applied | max applied | layers touched | cache seq length |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 29.67 | 29.67 | 14 | 48 | 32 | 605 |

## Reading

- This is the first true cache-state transport run: previous-frame K/V states are copied from source token slots to target token slots across `32` layers before reuse.
- The run keeps `1/1` task success and reports wrist reuse `11.21%`, slightly above the transport-target mask-only bridge at `10.65%`.
- The average step time rises to `833.14 ms` because the current implementation does duplicate CPU/Python selection work and many layer-wise tensor copies. This is an optimization target, not a final systems result.
- Next work is to fuse selection/transport with the existing VLA-Cache path and reduce overhead before scaling experiments.

## Artifacts

- KV run: `artifacts/remote/stage1-georeuse-kv-transport-target-filter/with-georeuse-kv-transport-target-filter-tasks-0-trials-1-seed-7-20260930`
- machine-readable summary: `analysis/stage1_georeuse_kv_transport_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_kv_transport_20260930.svg`
