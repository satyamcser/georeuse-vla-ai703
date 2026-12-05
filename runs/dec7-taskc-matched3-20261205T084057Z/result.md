# Task C 3-arm engineering run

**Engineering run under host load, not certification.** Host load (1-min) mean 87.1, max 88.0 on 64 cores.

| Arm | Episodes OK | Warmed queries | Mean ms | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| full | 24/24 | 252 | 163.13 | 161.92 | 174.78 |
| official | 24/24 | 252 | 159.83 | 154.41 | 178.60 |
| georeuse | 24/24 | 258 | 172.47 | 166.36 | 191.02 |

| Paired (seed x repeat blocks) | Blocks | Mean ms | Median ms | Min | Max | Blocks < 0 |
|---|---:|---:|---:|---:|---:|---:|
| georeuse_minus_official | 6 | +12.65 | +11.28 | -6.87 | +31.54 | 1 |
| official_minus_full | 6 | -3.30 | -6.61 | -8.29 | +11.80 | 5 |
| georeuse_minus_full | 6 | +9.34 | +7.37 | +2.39 | +24.29 | 0 |
