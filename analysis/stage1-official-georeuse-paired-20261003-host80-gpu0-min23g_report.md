# Same-GPU Paired Profile

Host `user-System-Product-Name`; physical GPU `0`; 12 invocations / 48 episodes. All planned case identities and query records validated.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 214.69 | 227.76 |
| all_query_timing: queries | 312.00 | 312.00 |
| all_query_timing: mean_ms | 228.39 | 237.84 |
| all_query_timing: median_ms | 213.70 | 226.53 |
| all_query_timing: p95_ms | 235.24 | 252.88 |
| warmed_query_timing: queries | 258.00 | 258.00 |
| warmed_query_timing: mean_ms | 214.54 | 227.72 |
| warmed_query_timing: median_ms | 213.20 | 225.97 |
| warmed_query_timing: p95_ms | 225.06 | 243.72 |

Matched GeoReuse minus official query delta: +13.07 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 215.00 | 228.45 | +13.45 ms (+6.3%) |
| 7 | 1 | 213.87 | 229.16 | +15.28 ms (+7.1%) |
| 7 | 2 | 210.88 | 228.61 | +17.73 ms (+8.4%) |
| 7 | 9 | 212.88 | 228.99 | +16.11 ms (+7.6%) |
| 11 | 0 | 217.98 | 226.64 | +8.66 ms (+4.0%) |
| 11 | 1 | 215.59 | 227.33 | +11.74 ms (+5.4%) |
| 11 | 2 | 214.46 | 228.60 | +14.14 ms (+6.6%) |
| 11 | 9 | 215.75 | 227.17 | +11.42 ms (+5.3%) |
| 13 | 0 | 216.04 | 229.20 | +13.16 ms (+6.1%) |
| 13 | 1 | 217.16 | 226.18 | +9.02 ms (+4.2%) |
| 13 | 2 | 212.61 | 225.96 | +13.35 ms (+6.3%) |
| 13 | 9 | 214.11 | 226.87 | +12.76 ms (+6.0%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry/KV summaries remain enabled; this is an instrumented profile.
