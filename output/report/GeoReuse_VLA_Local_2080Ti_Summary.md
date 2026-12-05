# GeoReuse VLA on the RTX 2080 Ti

**2 December 2026.** The local engineering smoke preserved all recorded geometry decisions and reproduced the captured cache transport byte for byte. The measured medians showed no speedup on this workload. The local run replayed saved inputs and performed zero model initializations, action queries, or rollouts.

| Local measurement | Reference median | Candidate median | Median paired change |
| --- | ---: | ---: | ---: |
| CPU geometry replay, ms per saved query | 0.7088 eager | 0.7185 deferred | +0.0094 |
| RTX 2080 Ti copy, ms per 27-move operation | 0.0820 PyTorch | 0.0848 two-kernel | +0.0010 |

- The CPU replay used ten recorded query inputs and preserved all 18 per-camera selection and wrist-risk outputs. Both variants computed 18 correspondences. Only query 2 staged moves, with 27 source-to-target copies.
- The GPU passed 48 synthetic parity cases and an exact comparison against the CPU reference on three captured BF16 cache layers. Layer 2 received the moves. Layers 0 and 1 remained byte-identical. Peak PyTorch allocation was 57.1 MiB and peak reservation was 62.0 MiB for the GPU experiment.
- Each measurement used 12 alternating-order pairs after six warmup pairs. GPU time included setup, staging, copies, and synchronization. RustDesk shared the device. The PyTorch sample p95 was 1.7932 ms and the candidate p95 was 0.0900 ms. With 12 observations, the sample p95 is the maximum. Treat the tail difference as descriptive.

## Historical task evidence

An earlier paired production profile recorded **24/24 successes per condition**. The mean warmed episode query time was 205.97 ms for official VLA-Cache and 208.36 ms for GeoReuse, a **+2.39 ms/query** gap. The comparison covered four tasks and three seed blocks under the cache-epoch protocol. Repeated deterministic trials supplied timing repeats. The animated presentation includes a historical replay of ten saved camera frames from a separate task 0 diagnostic. Its playback pace is illustrative.

## Status

The local experiment verified component behavior. End-to-end improvement and current task-success parity remain unmeasured. The larger observer control and the three-condition matched comparison remain pending. The eight-gate readiness ledger records five passes and three unknowns. Formal Stage 1 certification remains open.

- [Local result and raw timing pairs](../../runs/georeuse-local-2080ti-20261202T122126Z/result.json)
- [Historical paired production profile](../../analysis/stage1_paired_cache_epoch_production_20261003_report.md)
- [Stage 1 readiness ledger](../../analysis/stage1_gate_ledger_20261201T1225Z.json)
