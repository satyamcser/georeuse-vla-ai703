# Same-GPU Paired Profile

Host `user-System-Product-Name`; physical GPU `0`; 12 invocations / 48 episodes. All planned case identities and query records validated.
Trace mode: `production`.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 211.21 | 214.52 |
| all_query_timing: queries | 312.00 | 312.00 |
| all_query_timing: mean_ms | 220.75 | 224.24 |
| all_query_timing: median_ms | 209.04 | 213.10 |
| all_query_timing: p95_ms | 240.71 | 247.87 |
| warmed_query_timing: queries | 258.00 | 258.00 |
| warmed_query_timing: mean_ms | 211.40 | 214.45 |
| warmed_query_timing: median_ms | 208.68 | 212.69 |
| warmed_query_timing: p95_ms | 232.27 | 230.14 |

Matched GeoReuse minus official query delta: +3.31 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 209.47 | 213.99 | +4.52 ms (+2.2%) |
| 7 | 1 | 213.24 | 212.33 | -0.91 ms (-0.4%) |
| 7 | 2 | 209.87 | 214.61 | +4.73 ms (+2.3%) |
| 7 | 9 | 210.77 | 214.54 | +3.77 ms (+1.8%) |
| 11 | 0 | 209.31 | 216.28 | +6.97 ms (+3.3%) |
| 11 | 1 | 212.06 | 215.22 | +3.17 ms (+1.5%) |
| 11 | 2 | 212.78 | 211.21 | -1.57 ms (-0.7%) |
| 11 | 9 | 211.60 | 214.94 | +3.33 ms (+1.6%) |
| 13 | 0 | 210.17 | 216.44 | +6.27 ms (+3.0%) |
| 13 | 1 | 213.05 | 216.17 | +3.13 ms (+1.5%) |
| 13 | 2 | 210.49 | 213.19 | +2.71 ms (+1.3%) |
| 13 | 9 | 211.70 | 215.36 | +3.65 ms (+1.7%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry timing and KV summary trace writes were disabled.
