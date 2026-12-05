# Same-GPU Paired Profile

Host `user-System-Product-Name`; physical GPU `0`; 12 invocations / 48 episodes. All planned case identities and query records validated.
Trace mode: `production`.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 213.89 | 222.46 |
| all_query_timing: queries | 312.00 | 312.00 |
| all_query_timing: mean_ms | 224.44 | 232.17 |
| all_query_timing: median_ms | 212.73 | 221.11 |
| all_query_timing: p95_ms | 242.01 | 248.86 |
| warmed_query_timing: queries | 258.00 | 258.00 |
| warmed_query_timing: mean_ms | 213.99 | 222.45 |
| warmed_query_timing: median_ms | 212.09 | 220.21 |
| warmed_query_timing: p95_ms | 228.93 | 238.58 |

Matched GeoReuse minus official query delta: +8.57 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 213.66 | 224.45 | +10.78 ms (+5.0%) |
| 7 | 1 | 216.27 | 223.98 | +7.71 ms (+3.6%) |
| 7 | 2 | 209.92 | 221.08 | +11.15 ms (+5.3%) |
| 7 | 9 | 216.67 | 223.55 | +6.87 ms (+3.2%) |
| 11 | 0 | 213.91 | 221.57 | +7.66 ms (+3.6%) |
| 11 | 1 | 214.87 | 222.49 | +7.62 ms (+3.5%) |
| 11 | 2 | 214.08 | 220.12 | +6.04 ms (+2.8%) |
| 11 | 9 | 214.48 | 224.53 | +10.04 ms (+4.7%) |
| 13 | 0 | 213.77 | 223.05 | +9.28 ms (+4.3%) |
| 13 | 1 | 213.72 | 221.57 | +7.84 ms (+3.7%) |
| 13 | 2 | 210.25 | 220.93 | +10.68 ms (+5.1%) |
| 13 | 9 | 215.01 | 222.17 | +7.16 ms (+3.3%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry timing and KV summary trace writes were disabled.
