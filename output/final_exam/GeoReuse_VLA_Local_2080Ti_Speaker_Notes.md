# GeoReuse VLA on the RTX 2080 Ti

Speaker notes for the final exam presentation

## 1. Geometry-aware KV reuse

- Open with the question. Can geometry guide cache reuse while preserving the decisions that drive a robot policy?
- The final local run exercises saved inputs. The cover shows a real historical frame from the simulator.

**Evidence**

- `artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528`
- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 2. The local replay preserved decisions and bytes

- Separate correctness from speed. The run preserves decisions and bytes, and the medians do not establish a latency win.
- The real-cache check touched one layer of a captured three-layer cache. All other cache bytes also match the CPU reference.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 3. How geometry guides reuse

- Advance through capture, projection and selection. Explain why a moving camera cannot give a reliable same-pixel correspondence by itself.
- The forced refresh preserves verified geometry lineage. If capture or visibility cannot support reuse, keep the established fallback.
- Deferral changes when correspondence is computed. Frame capture and retention still happen at the original query boundary.

**Evidence**

- `analysis/georeuse_geometry_handoff_20261201.md`
- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 4. Two cameras observe the same task

- Play the embedded eight-second replay. Point out that the views are 256-by-256 geometry captures and each saved query appears once in order.
- The equal hold times are for presentation. They do not imply the simulator or robot moved at the playback cadence.

**Evidence**

- `artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528`

## 5. Two kernels preserve the copy snapshot

- Reveal gather before scatter. A separate scratch snapshot preserves sources in cycles and repeated-source moves.
- The captured-cache parity check counts all six key and value tensors. Integer word transport preserves BF16 bits on Turing.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`
- `analysis/kv_batched_copy_probe.py`

## 6. Neither local component improved median time

- The left and right panels use different units and scales. Do not sum them into an end-to-end latency estimate.
- Read the paired deltas as candidate minus reference. The shared-GPU copy p95 was 1.7932 ms for PyTorch and 0.0900 ms for the candidate, equal to the maximum with 12 samples.
- Peak PyTorch GPU allocation was 57.1 MiB and peak reservation was 62.0 MiB across the smoke run.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 7. The historical policy gap remains open

- Historical policy evidence and local component evidence answer different questions. The historical study used the cache-epoch protocol and recorded 252 and 258 warmed queries.
- The three planned policy conditions are full inference, faithful official VLA-Cache, and optimized GeoReuse.
- Five of eight engineering gates have passed. The live observer control, resource duration, and frozen matched protocol still need verification before that benchmark.

**Evidence**

- `analysis/stage1_paired_cache_epoch_production_20261003_report.md`
- `analysis/stage1_gate_ledger_20261201T1225Z.json`
