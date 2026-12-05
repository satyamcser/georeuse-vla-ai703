# Same-GPU Paired Profile

Host `user-System-Product-Name`; physical GPU `0`; 12 invocations / 48 episodes. All planned case identities and query records validated.
Trace mode: `production`.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 211.21 | 215.88 |
| all_query_timing: queries | 312.00 | 312.00 |
| all_query_timing: mean_ms | 220.62 | 226.48 |
| all_query_timing: median_ms | 208.98 | 213.34 |
| all_query_timing: p95_ms | 246.83 | 249.97 |
| warmed_query_timing: queries | 258.00 | 258.00 |
| warmed_query_timing: mean_ms | 211.04 | 215.99 |
| warmed_query_timing: median_ms | 208.47 | 212.88 |
| warmed_query_timing: p95_ms | 233.11 | 241.92 |

Matched GeoReuse minus official query delta: +4.67 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 213.56 | 213.76 | +0.20 ms (+0.1%) |
| 7 | 1 | 210.44 | 219.96 | +9.51 ms (+4.5%) |
| 7 | 2 | 208.97 | 213.14 | +4.17 ms (+2.0%) |
| 7 | 9 | 210.44 | 219.99 | +9.55 ms (+4.5%) |
| 11 | 0 | 211.96 | 215.61 | +3.64 ms (+1.7%) |
| 11 | 1 | 212.40 | 214.10 | +1.70 ms (+0.8%) |
| 11 | 2 | 208.26 | 214.35 | +6.09 ms (+2.9%) |
| 11 | 9 | 209.04 | 213.70 | +4.65 ms (+2.2%) |
| 13 | 0 | 212.97 | 216.03 | +3.06 ms (+1.4%) |
| 13 | 1 | 210.91 | 215.55 | +4.64 ms (+2.2%) |
| 13 | 2 | 213.15 | 219.01 | +5.86 ms (+2.8%) |
| 13 | 9 | 212.45 | 215.41 | +2.96 ms (+1.4%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry timing and KV summary trace writes were disabled.
