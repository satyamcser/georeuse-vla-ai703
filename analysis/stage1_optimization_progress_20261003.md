# Stage 1 Optimization Progress

3 October 2026. Validated completed same-physical-GPU reports only; no new experiments executed.

![Production overhead trend](/home/satyam/Documents/AI.703/analysis/stage1_optimization_progress_20261003.png)

| Profile | Traces | Official / GeoReuse warmed ms | Matched overhead ms | Descriptive seed interval ms | Success official / GeoReuse |
|---|---|---:|---:|---:|---:|
| Initial instrumented | instrumented | 214.54 / 227.72 | +13.07 | [11.49, 15.64] | 24/24 / 24/24 |
| Selection optimization | instrumented | 215.03 / 225.24 | +10.03 | [8.70, 11.09] | 24/24 / 24/24 |
| Production baseline | production | 213.99 / 222.45 | +8.57 | [7.84, 9.13] | 24/24 / 24/24 |
| KV copies / mapping | production | 213.96 / 220.40 | +6.49 | [5.91, 7.42] | 24/24 / 24/24 |
| Scalar finite checks | production | 211.04 / 215.99 | +4.67 | [4.02, 5.86] | 24/24 / 24/24 |
| Private depth buffer | production | 210.86 / 214.38 | +3.52 | [1.43, 5.82] | 24/24 / 24/24 |
| SE3 finite validation | production | 211.40 / 214.45 | +3.31 | [2.98, 3.94] | 24/24 / 24/24 |

## Interpretation

- Sequential profiles are descriptive, not isolated causal ablations.
- Instrumented and production trace modes are distinct conditions.
- Only three seed blocks; intervals descriptive, not significance claims.
- Deterministic timing repeats are not independent quality trials.
- Matched episode overhead differs from the difference of query-weighted means.
- Positive end-to-end speedup and the full research program remain outstanding.

GPU availability is checked before each launch/case; those checks do not guarantee exclusivity throughout a case. CPU component gains must not be used as causal explanations for larger sequential rollout changes.

## Evidence

- [Initial instrumented](/home/satyam/Documents/AI.703/analysis/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g_report.md)
- [Selection optimization](/home/satyam/Documents/AI.703/analysis/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-selection-opt_report.md)
- [Production baseline](/home/satyam/Documents/AI.703/analysis/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-production-notrace_report.md)
- [KV copies / mapping](/home/satyam/Documents/AI.703/analysis/stage1-paired-20261003-host80-gpu0-kv-copy-selection-opt_report.md)
- [Scalar finite checks](/home/satyam/Documents/AI.703/analysis/stage1-paired-20261003-host80-gpu0-scalar-finite-opt_report.md)
- [Private depth buffer](/home/satyam/Documents/AI.703/analysis/stage1-paired-20261003-host80-gpu0-private-depth-buffer_report.md)
- [SE3 finite validation](/home/satyam/Documents/AI.703/analysis/stage1-paired-20261003-host80-gpu0-se3-finite-validation_report.md)
