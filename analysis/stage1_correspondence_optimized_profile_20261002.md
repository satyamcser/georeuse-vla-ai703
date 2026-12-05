# Stage 1 Correspondence-Optimized Profile

Date: 2026-10-02

## Scope

- Suite: LIBERO-Spatial.
- Tasks: `0, 1, 2, 9`; seeds `7, 11, 13`; one trial per task/seed.
- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.
- Host/GPU: `143.248.201.62`, physical GPU `7`.
- Run type: non-training evaluation/profile.
- Other users' processes were not killed, stopped, or modified.

## Result

| metric | batched capture | correspondence optimized | delta |
|---|---:|---:|---:|
| success | 12/12 | 12/12 | 0 |
| mean step ms | 250.14 | 243.87 | -6.28 ms (-2.5%) |
| primary reuse | 30.65% | 30.65% | +0.00 pp |
| wrist reuse | 32.18% | 32.18% | +0.00 pp |
| timing records | 156 | 156 | +0 |
| KV transport records | 9 | 9 | +0 |
| frame capture ms/query | 4.37 | 5.51 | +26.2% |
| before-get-action ms/query | 6.23 | 6.89 | +10.7% |
| geometry join ms/query | 1.96 | 2.07 | +5.6% |
| correspondence ms/query | 1.50 | 0.77 | -49.0% |
| KV staging ms/query | 0.48 | 0.62 | +27.7% |
| wrist-risk ms/query | 0.12 | 0.11 | -9.1% |

Optimized task breakdown:

| task | success | optimized mean step ms |
|---:|---:|---:|
| 0 | 3/3 | 434.99 |
| 1 | 3/3 | 201.73 |
| 2 | 3/3 | 168.40 |
| 9 | 3/3 | 170.35 |

## Interpretation

- The optimized correspondence code preserved `12/12` success on the same mixed subset.
- The intended CPU bucket improved: token correspondence dropped from `1.50 ms/query` to `0.77 ms/query`.
- Geometry join stayed essentially flat, so it is now a clearer next CPU-side target.
- Mean step time is lower than the previous batched-capture profile, but the first episode of each seed still carries warmup/runtime noise; treat this as profile evidence, not a final official speedup claim.
- The explicit KV transport path still fired: `9` KV transport records, with `30.67` mean requested/applied moves.
