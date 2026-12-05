# GeoReuse VLA published-baseline comparison

Speaker notes for the final exam presentation, 7 December 2026 version

## 1. Geometry-aware KV reuse

- Open with the question. Can geometry guide cache reuse while preserving the decisions that drive a robot policy?
- The RTX 2080 Ti experiments exercise saved inputs. The new comparison uses published VLA-Cache and DIS-FAST at two component boundaries.

**Evidence**

- `artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528`
- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 2. Copy speed improves with decoder depth

- Start with the hypothesis. Batching removes per-layer launch overhead, so its advantage should grow with decoder depth.
- The 18 decisions come from a saved geometry replay. The 26 scaling rows use profile-matched synthetic caches, with 64 paired timings per row.
- The speedup describes one copy configuration. The saved-query fidelity check asks a separate question about the contents that were moved.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`
- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json`
- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json`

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

## 6. The one-layer check showed no median gain

- The left and right panels use different units and scales. Do not sum them into an end-to-end latency estimate.
- Read the paired deltas as candidate minus reference. The shared-GPU copy p95 was 1.7932 ms for PyTorch and 0.0900 ms for the candidate, equal to the maximum with 12 samples.
- Peak PyTorch GPU allocation was 57.1 MiB and peak reservation was 62.0 MiB across the smoke run.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 7. The copy advantage grows with active layers

- The figure isolates 27 moves and contiguous BF16. Timing includes staging, scratch allocation, both copies and GPU synchronization.
- At 30 layers the paired median delta was −0.354 ms/op. The descriptive block-bootstrap interval was −0.356 to −0.350 ms/op.
- Across all 26 cells, every byte matched. That includes repeated sources, cycles, BF16, FP32, both layouts, and two untouched layers.
- The full sweep tested 1 to 128 moves. GPU allocator peaks across the sweep were 1,368 MiB allocated and 1,470 MiB reserved.

**Evidence**

- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json`
- `analysis/georeuse_local_2080_scaling.py`

## 8. Moving wrist values helps some slots

- The comparison uses the same saved fresh V vector for both errors. Compare the previous value at the target slot with the previous value at the geometry-selected source.
- Negative bars favor transport. The mean paired change was −0.0437, but p95 error changed from 1.232 to 1.237. The largest paired increase was source slot 348 to target 299.
- The selected slots share one query. This measures V-vector fidelity and cannot establish action agreement, physical correctness, or success rates.

**Evidence**

- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json`
- `analysis/georeuse_wrist_value_shadow_20261202.md`

## 9. The trace left little room for copy savings

- The trace contained 234 queries without staged moves, six with 24 moves, six with 32, and 12 with 36. A staged move count does not guarantee a copy was applied.
- Weight the local median of the paired time savings at each positive move count by its historical frequency. The resulting 0.031 ms/query is a cross-run scenario.
- The gap divided by 24/258 gives 25.72 ms of savings required per positive query. Capture and correspondence join are timing targets for a matched follow-up.

**Evidence**

- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json`
- `analysis/stage1_paired_overhead_breakdown_20261003.md`
- `analysis/stage1_paired_cache_epoch_production_20261003_report.md`

## 10. Fresher cache wins at the same reuse budget

- Start from the official model’s actual unforwarded layer-2 slots. Give both new rankings exactly the same per-query retention count and static-minus-attention pool.
- Every source has known reset and query lineage and exact native cache bytes. The full-fresh target is used only after ranking.
- The mean is an equal-weight average over the nine query means. Value error fell in eight queries and tied in the first, when all candidates had the same age.
- All 1,010 eligible official-pool observations retained their original patch under the geometry check. The gain here comes from source freshness. The candidate never changes the actual rollout.

**Evidence**

- `runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json`
- `https://arxiv.org/abs/2502.02175`

## 11. Wrist geometry was faster than DIS-FAST

- DIS is published RGB optical flow. Geometry uses the recorded metric depth and pose. Both map backward, into the same previous cache, with same-position fallback.
- Every method is scored on all 2,304 target slots against fresh layer-2 values. DIS moved 1,432 values, geometry moved 834. The geometry p95 was 1.304 and DIS was 1.301.
- The timing begins with captured, calibrated inputs and includes assignment. DIS timing includes grayscale conversion and optical flow. There were 288 paired timings.
- Geometry had lower error in three of nine queries. A geometry speed win is supported on this component. DIS won on mean fidelity.

**Evidence**

- `runs/georeuse-wrist-dis-20261202T1541Z/result.json`
- `https://arxiv.org/abs/1603.03590`

## 12. Is geometry-unsafe reuse actually harmful?

- VLA-Cache's final reuse set is what survives its own attention filter. We joined those exact token ids with geometry captured at the same query.
- Primary camera: 39 of 893 reused tokens (4.4%) were unsafe at the same position. That is close to the roughly 5% kill threshold in the plan.
- Wrist camera: 900 of 918 (98.0%) were unsafe, 455 needing transport and 445 recomputation.
- Those same historical VLA-Cache episodes succeeded 24 of 24. Geometry-unsafe does not yet mean harmful. A controlled camera-shift success test has to answer that.

**Evidence**

- `artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe`
- `runs/dec7-stage0-kill-test-audit-20261205T080001Z/result.json`

## 13. Camera shifts break same-token reuse in projection

- Slate bars are measured: official static selection on shifted frames of one scene, before the attention filter. About 61% unsafe at 3 and 5 cm, almost all from the depth check rather than patch motion.
- Teal bars are a projection: real post-attention ids from a separate unshifted rollout joined to the shift geometry. Under a real shift both selections would change.
- The 29 September projection lacked the 180-degree rotation (it showed 72.7% and 88.8%). Neither version corrects the center crop.
- The direct measurement needs one short GPU capture on the shifted frame.

**Evidence**

- `runs/dec7-stage0-kill-test-audit-20261205T080001Z/result.json`
- `analysis/STAGE0_REFINEMENT_REPORT_20260929.md`

## 14. Capture and join dominate the overhead

- Left: historical instrumented buckets from 258 warmed queries. Buckets overlap and do not add up to the gap.
- Right: every verified optimization so far, about 0.07 ms per query together, about 3% of the +2.39 ms gap.
- The new static-camera shortcut matched all 18 saved replay decisions and saves 0.017 ms per query. It cannot touch capture or join.
- Micro-optimizations will not close the gap. The force-refresh capture path is the next real target.

**Evidence**

- `analysis/stage1_paired_overhead_breakdown_20261003.md`
- `runs/dec7-static-camera-replay-20261205T075819Z/result.json`

## 15. The historical policy gap remains open

- Historical policy evidence and local component evidence answer different questions. The historical study used the cache-epoch protocol and recorded 252 and 258 warmed queries.
- The three planned policy conditions are full inference, faithful official VLA-Cache, and optimized GeoReuse.
- Five of eight engineering gates have passed. The live observer control, resource duration, and frozen matched protocol still need verification before that benchmark.

**Evidence**

- `analysis/stage1_paired_cache_epoch_production_20261003_report.md`
- `analysis/stage1_gate_ledger_20261201T1225Z.json`
