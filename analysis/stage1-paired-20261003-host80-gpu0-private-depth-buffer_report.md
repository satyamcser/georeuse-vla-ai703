# Same-GPU Paired Profile

Host `user-System-Product-Name`; physical GPU `0`; 12 invocations / 48 episodes. All planned case identities and query records validated.
Trace mode: `production`.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 210.73 | 214.25 |
| all_query_timing: queries | 312.00 | 312.00 |
| all_query_timing: mean_ms | 220.21 | 224.40 |
| all_query_timing: median_ms | 209.00 | 212.99 |
| all_query_timing: p95_ms | 243.64 | 249.50 |
| warmed_query_timing: queries | 258.00 | 258.00 |
| warmed_query_timing: mean_ms | 210.86 | 214.38 |
| warmed_query_timing: median_ms | 208.56 | 212.63 |
| warmed_query_timing: p95_ms | 228.06 | 230.27 |

Matched GeoReuse minus official query delta: +3.52 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 210.68 | 212.71 | +2.03 ms (+1.0%) |
| 7 | 1 | 209.99 | 213.57 | +3.58 ms (+1.7%) |
| 7 | 2 | 211.63 | 211.47 | -0.16 ms (-0.1%) |
| 7 | 9 | 212.63 | 212.90 | +0.27 ms (+0.1%) |
| 11 | 0 | 208.55 | 215.90 | +7.35 ms (+3.5%) |
| 11 | 1 | 211.82 | 214.20 | +2.38 ms (+1.1%) |
| 11 | 2 | 213.83 | 211.12 | -2.71 ms (-1.3%) |
| 11 | 9 | 209.66 | 215.90 | +6.24 ms (+3.0%) |
| 13 | 0 | 209.58 | 212.48 | +2.90 ms (+1.4%) |
| 13 | 1 | 211.17 | 218.70 | +7.53 ms (+3.6%) |
| 13 | 2 | 208.22 | 215.07 | +6.84 ms (+3.3%) |
| 13 | 9 | 210.97 | 216.99 | +6.02 ms (+2.9%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry timing and KV summary trace writes were disabled.
