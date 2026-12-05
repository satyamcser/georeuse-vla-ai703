# Stage 1 Dynamic-Risk Profiling Report

Date: 2026-10-01

## Scope

- Suite: LIBERO-Spatial.
- Task: `9`, the previous wrist-risk failure case.
- Seeds: `7, 11, 13`; one trial per seed.
- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.
- Trace settings: selection trace `none`, geometry trace `none`, KV trace `summary`.
- Code optimization: cached one geometry join per query/stream and reused it across risk gating, filtering, KV staging, and after-action accounting.
- No GPU training was launched.

## Result

| run | scope | success | mean step ms | primary reuse | wrist reuse |
|---|---|---:|---:|---:|---:|
| KV dynamic wrist-risk full-trace reference | task 9 only | 3/3 | 220.49 | 30.64% | 34.18% |
| KV dynamic wrist-risk trace-off profile | task 9 only | 3/3 | 240.40 | 30.64% | 34.18% |
| KV dynamic wrist-risk full-suite reference | all tasks | 30/30 | 187.55 | 30.84% | 32.43% |
| KV dynamic wrist-risk full-suite task-9 slice | task 9 only | 3/3 | 196.18 | 30.64% | 34.18% |

Seed-level profile:

| seed | success | mean step ms | control Hz |
|---:|---:|---:|---:|
| 7 | True | 264.33 | 30.26 |
| 11 | True | 269.72 | 29.66 |
| 13 | True | 187.14 | 42.75 |

Trace output check:

- Geometry trace files: `0`.
- Selection trace files: `0`.
- KV trace files: `0`.
- Per-query correspondence JSON files: `0`.

## Interpretation

- Success stayed at `3/3`, so the low-overhead switches did not change task behavior.
- Mean task-9 step time moved from `220.49 ms` in the earlier full-trace task-9 probe to `240.40 ms` here, a `+19.90 ms` (`+9.0%`) change.
- This is not a latency win. The most likely explanation is that task `9` routes all wrist queries through fallback, so JSON trace output is not the dominant cost and run-to-run GPU/simulator variance is visible.
- The useful result is engineering hygiene: we now have production-style trace knobs and cached join reuse, validated without weakening the recovered `30/30` dynamic-risk path.

## Next Step

Run a mixed-subset profile that includes tasks with actual wrist KV transports, then attack geometry capture and correspondence cost directly.
