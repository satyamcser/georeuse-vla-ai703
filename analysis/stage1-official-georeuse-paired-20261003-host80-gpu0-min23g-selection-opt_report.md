# Same-GPU Paired Profile

Host `user-System-Product-Name`; physical GPU `0`; 12 invocations / 48 episodes. All planned case identities and query records validated.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 214.94 | 224.98 |
| all_query_timing: queries | 312.00 | 312.00 |
| all_query_timing: mean_ms | 224.78 | 234.89 |
| all_query_timing: median_ms | 214.18 | 224.15 |
| all_query_timing: p95_ms | 238.70 | 249.53 |
| warmed_query_timing: queries | 258.00 | 258.00 |
| warmed_query_timing: mean_ms | 215.03 | 225.24 |
| warmed_query_timing: median_ms | 213.74 | 223.37 |
| warmed_query_timing: p95_ms | 230.31 | 241.63 |

Matched GeoReuse minus official query delta: +10.03 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 214.25 | 224.76 | +10.52 ms (+4.9%) |
| 7 | 1 | 215.99 | 227.45 | +11.46 ms (+5.3%) |
| 7 | 2 | 213.26 | 224.72 | +11.46 ms (+5.4%) |
| 7 | 9 | 216.22 | 227.13 | +10.91 ms (+5.0%) |
| 11 | 0 | 216.32 | 223.47 | +7.15 ms (+3.3%) |
| 11 | 1 | 215.00 | 224.03 | +9.03 ms (+4.2%) |
| 11 | 2 | 213.72 | 223.46 | +9.75 ms (+4.6%) |
| 11 | 9 | 216.22 | 225.11 | +8.89 ms (+4.1%) |
| 13 | 0 | 213.32 | 220.73 | +7.40 ms (+3.5%) |
| 13 | 1 | 215.27 | 224.04 | +8.77 ms (+4.1%) |
| 13 | 2 | 214.24 | 227.35 | +13.11 ms (+6.1%) |
| 13 | 9 | 215.52 | 227.48 | +11.95 ms (+5.5%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry/KV summaries remain enabled; this is an instrumented profile.
