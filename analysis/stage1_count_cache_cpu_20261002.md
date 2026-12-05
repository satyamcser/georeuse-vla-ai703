# Count-Cache CPU Benchmark

Semantic scanning ablation generated from production builder AST; not an archived historical revision.

Synthetic CPU workload; full join includes construction/counting overhead. No GPU, simulator, neural model, or rollout performance is measured.

Host: `satyam-B860M-DS3H`; CPU affinity: `[0]`; paired repetitions: 21.

| Candidates / case | Summary scan us | Summary cached us | Full join scan us | Full join cached us | Paired join delta us (95% interval) |
|---|---:|---:|---:|---:|---|
| 0 / static | 0.43 | 0.10 | n/a | n/a | n/a |
| 64 / mixed | 15.07 | 0.14 | 213.91 | 201.15 | -13.34 [-14.22, -12.76] |
| 128 / mixed | 28.44 | 0.14 | 420.77 | 393.12 | -27.83 [-30.25, -24.58] |
| 256 / mixed | 55.68 | 0.14 | 833.86 | 776.54 | -54.00 [-60.82, -51.91] |
| 128 / static | 27.83 | 0.14 | 462.68 | 435.09 | -28.33 [-30.92, -25.14] |
| 128 / collisions | 28.29 | 0.14 | 428.28 | 397.23 | -28.81 [-30.93, -27.65] |

All cases produced identical decisions and summary values. Negative paired deltas favor cached counts. Intervals describe within-process repeated measurements and do not establish cross-machine or end-to-end speedup.
