# Same-GPU Paired Profile

Host `user-System-Product-Name-81`; physical GPU `1`; 12 invocations / 48 episodes. All planned case identities and query records validated.
Trace mode: `production`.
Temporal protocol: `cache-epoch`.

| Metric | Official VLA-Cache | GeoReuse |
|---|---:|---:|
| Success | 24/24 | 24/24 |
| Matched episode mean warmed query ms | 205.97 | 208.36 |
| all_query_timing: queries | 306.00 | 312.00 |
| all_query_timing: mean_ms | 214.94 | 217.65 |
| all_query_timing: median_ms | 203.41 | 206.76 |
| all_query_timing: p95_ms | 240.83 | 244.78 |
| warmed_query_timing: queries | 252.00 | 258.00 |
| warmed_query_timing: mean_ms | 205.97 | 208.32 |
| warmed_query_timing: median_ms | 202.75 | 206.04 |
| warmed_query_timing: p95_ms | 234.78 | 229.30 |

Matched GeoReuse minus official query delta: +2.39 ms.

| Seed | Task | Official query ms | GeoReuse query ms | Delta |
|---:|---:|---:|---:|---:|
| 7 | 0 | 203.16 | 211.74 | +8.59 ms (+4.2%) |
| 7 | 1 | 209.21 | 210.61 | +1.41 ms (+0.7%) |
| 7 | 2 | 205.07 | 207.85 | +2.78 ms (+1.4%) |
| 7 | 9 | 206.78 | 208.36 | +1.58 ms (+0.8%) |
| 11 | 0 | 208.38 | 206.26 | -2.12 ms (-1.0%) |
| 11 | 1 | 206.21 | 213.17 | +6.96 ms (+3.4%) |
| 11 | 2 | 199.33 | 204.21 | +4.87 ms (+2.4%) |
| 11 | 9 | 203.33 | 207.28 | +3.94 ms (+1.9%) |
| 13 | 0 | 210.22 | 208.90 | -1.32 ms (-0.6%) |
| 13 | 1 | 208.15 | 206.68 | -1.47 ms (-0.7%) |
| 13 | 2 | 203.63 | 207.18 | +3.55 ms (+1.7%) |
| 13 | 9 | 208.14 | 208.07 | -0.07 ms (-0.0%) |

Repeated deterministic trials are timing repeats, not independent quality samples.
Only three seed blocks; bootstrap intervals are descriptive, not a final significance claim.
Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.
Query timing measures full get_action action-chunk latency, not individual control steps.
GeoReuse diagnostic geometry timing and KV summary trace writes were disabled.
