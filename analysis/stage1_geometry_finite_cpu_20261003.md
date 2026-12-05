# Scalar Finite Checks: Full Geometry Join CPU Benchmark

Only the two/three-coordinate finite-check helpers change; the reference substitutes
their preceding NumPy implementations into otherwise identical production joining,
validation, transport decisions, summaries, and collision handling. Single process,
single-thread environment, 21 paired repetitions with alternating order, 50 joins
per measurement after warmup. Raw samples and source hashes are retained in JSON.

All 64 full-join equivalence configurations matched, covering same/moved/mixed and
nonfinite inputs, 0/32/128/256 candidates, transport enabled/disabled, and collision
filter enabled/disabled. Additional server focused tests: 45 passed, including
NaN/infinity metadata handling in float32/float64; lint passed.

| Candidates | Local NumPy us | Local Scalar us | Server NumPy us | Server Scalar us |
|---:|---:|---:|---:|---:|
| 32 | 103.45 | 49.30 | 247.25 | 126.62 |
| 128 | 393.93 | 181.36 | 954.09 | 467.34 |
| 256 | 780.33 | 355.62 | 1912.44 | 927.95 |

Values are medians of per-join CPU measurement blocks on a synthetic mixed workload.
The server 128-candidate median paired delta was -484.87 us. This supports the
component optimisation, not GPU or end-to-end rollout speedup; paired inference
validation remains pending.

Raw results: `analysis/stage1_geometry_finite_cpu_20261003.json` and
`analysis/stage1_geometry_finite_cpu_server_20261003.json`.
New GPU run: `stage1-paired-20261003-host80-gpu0-scalar-finite-opt`.
