# Stage 1 Batched-Capture Profile

Date: 2026-10-01

## Scope

- Suite: LIBERO-Spatial.
- Tasks: `0, 1, 2, 9`; seeds `7, 11, 13`.
- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.
- Physical GPU: `7`, after occupancy check and user approval.
- No existing `michael` process was killed, stopped, or modified.
- No GPU training was launched.

## Result

| metric | before | after | delta |
|---|---:|---:|---:|
| success | 12/12 | 12/12 | 0 |
| mean step ms | 263.84 | 250.14 | -13.70 |
| frame capture ms/query | 9.49 | 4.37 | -54.0% |
| before-get-action ms/query | 11.82 | 6.23 | -47.3% |
| geometry join ms/query | 2.28 | 1.96 | -13.9% |
| correspondence ms/query | 1.80 | 1.50 | -16.6% |
| KV transport records | 9 | 9 | 0 |

## Interpretation

- The optimization worked on the intended bottleneck: calibrated frame capture dropped from `9.49 ms/query` to `4.37 ms/query`.
- Success stayed at `12/12`, and the explicit KV transport path still produced `9` records.
- Overall mean step time improved by `13.70 ms`, but this is still a shared-GPU measurement and should not be treated as a final latency claim.
- The next CPU-side targets are geometry join and token correspondence; the next systems target is a cleaner profiling window.
