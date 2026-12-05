# Same-GPU Paired Profile

Host `user-System-Product-Name`; physical GPU `0`; 12 invocations / 48 episodes. All planned case identities and query records validated.
Trace mode: `production`.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 213.95 | 220.44 |
| all_query_timing: queries | 312.00 | 312.00 |
| all_query_timing: mean_ms | 223.02 | 230.32 |
| all_query_timing: median_ms | 212.85 | 218.96 |
| all_query_timing: p95_ms | 231.99 | 249.92 |
| warmed_query_timing: queries | 258.00 | 258.00 |
| warmed_query_timing: mean_ms | 213.96 | 220.40 |
| warmed_query_timing: median_ms | 212.54 | 218.31 |
| warmed_query_timing: p95_ms | 227.94 | 235.46 |

Matched GeoReuse minus official query delta: +6.49 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 215.22 | 222.25 | +7.03 ms (+3.3%) |
| 7 | 1 | 214.59 | 221.38 | +6.79 ms (+3.2%) |
| 7 | 2 | 211.92 | 222.50 | +10.58 ms (+5.0%) |
| 7 | 9 | 215.78 | 221.04 | +5.26 ms (+2.4%) |
| 11 | 0 | 216.32 | 222.56 | +6.24 ms (+2.9%) |
| 11 | 1 | 214.33 | 221.26 | +6.92 ms (+3.2%) |
| 11 | 2 | 213.85 | 218.20 | +4.35 ms (+2.0%) |
| 11 | 9 | 214.72 | 221.73 | +7.01 ms (+3.3%) |
| 13 | 0 | 211.62 | 218.52 | +6.90 ms (+3.3%) |
| 13 | 1 | 214.06 | 216.75 | +2.70 ms (+1.3%) |
| 13 | 2 | 211.08 | 217.77 | +6.69 ms (+3.2%) |
| 13 | 9 | 213.90 | 221.26 | +7.37 ms (+3.4%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry timing and KV summary trace writes were disabled.
