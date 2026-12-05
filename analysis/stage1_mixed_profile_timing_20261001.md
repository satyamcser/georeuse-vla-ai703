# Stage 1 Mixed-Subset Timing Profile

Date: 2026-10-01

## Scope

- Suite: LIBERO-Spatial.
- Tasks: `0, 1, 2, 9`.
- Seeds: `7, 11, 13`; one trial per task/seed.
- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.
- Physical GPU: `7`, after occupancy check and user approval.
- No GPU training was launched.

## Result

- Success: `12/12`.
- Mean step time: `263.84 ms`.
- Primary reuse: `30.68%`.
- Wrist reuse: `31.46%`.
- Timing records: `159`.
- KV transport records: `9`.
- Mean requested/applied KV moves: `21.67` / `21.67`.

Task breakdown:

| task | success | mean step ms | mean Hz |
|---:|---:|---:|---:|
| 0 | 3/3 | 534.61 | 15.06 |
| 1 | 3/3 | 154.24 | 52.49 |
| 2 | 3/3 | 181.83 | 45.81 |
| 9 | 3/3 | 184.68 | 45.14 |

Timing buckets:

| bucket | mean per query ms | nonzero records |
|---|---:|---:|
| model action wrapper | 753.01 | 159 |
| frame capture | 9.49 | 159 |
| geometry join | 2.28 | 147 |
| token correspondence | 1.80 | 147 |
| KV move staging | 0.66 | 147 |
| wrist-risk decision | 0.11 | 147 |

Count totals:

- Geometry join calls: `294`.
- Geometry join cache hits: `312`.
- KV move staging calls: `156`.
- KV move staging moves: `195`.

## Interpretation

- This run is more useful than task9-only profiling because it generated real KV transport records.
- The measured GeoReuse CPU path is not dominated by JSON tracing. The largest GeoReuse-side bucket is calibrated frame capture, followed by geometry join and correspondence.
- The model action wrapper dominates absolute per-query time, but that includes upstream model/runtime work and shared-GPU contention, so final latency claims still need a cleaner profiling window.
- Task `0` was slow in every seed because it includes the first rollout after model load/warmup in each seed run.

## Next Step

Optimize calibrated frame capture and rerun the mixed subset during a cleaner GPU window before final latency claims.
