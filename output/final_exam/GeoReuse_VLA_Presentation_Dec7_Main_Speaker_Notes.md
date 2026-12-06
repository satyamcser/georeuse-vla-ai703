# GeoReuse VLA, Dec 7 main deck

Speaker notes for the tightened 7 December 2026 presentation. Slides after "Backup" are for questions only.

## 1. Geometry-aware KV reuse

- Open with the question. Can geometry guide cache reuse while preserving the decisions that drive a robot policy?
- The RTX 2080 Ti experiments exercise saved inputs. The new comparison uses published VLA-Cache and DIS-FAST at two component boundaries.

**Evidence**

- `artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528`
- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 2. Bottom line: geometry-aware reuse did not pay off

- Start with the answer. On LIBERO-Spatial, geometry-aware reuse paid off neither in speed nor in success.
- Speed: GeoReuse +12.6 ms per query vs VLA-Cache in the live 3-arm run; VLA-Cache only −3.3 ms vs full inference. Engineering run, host load 87/64, not certification.
- Success: every arm succeeded in every episode, even under 20 cm shifts and a 10° yaw that made all of VLA-Cache's primary reuse geometry-unsafe.
- The rest of the talk: what geometry does, what the components achieved, and why it did not add up end to end.

**Evidence**

- `runs/dec7-taskc-matched3-20261205T084057Z/result.json`
- `runs/dec7-shift-capture-62-20261205T085159Z/result.json`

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

## 5. Copy speed improves with decoder depth

- Start with the hypothesis. Batching removes per-layer launch overhead, so its advantage should grow with decoder depth.
- The 18 decisions come from a saved geometry replay. The 26 scaling rows use profile-matched synthetic caches, with 64 paired timings per row.
- The speedup describes one copy configuration. The saved-query fidelity check asks a separate question about the contents that were moved.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`
- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json`
- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json`

## 6. The trace left little room for copy savings

- The trace contained 234 queries without staged moves, six with 24 moves, six with 32, and 12 with 36. A staged move count does not guarantee a copy was applied.
- Weight the local median of the paired time savings at each positive move count by its historical frequency. The resulting 0.031 ms/query is a cross-run scenario.
- The gap divided by 24/258 gives 25.72 ms of savings required per positive query. Capture and correspondence join are timing targets for a matched follow-up.

**Evidence**

- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json`
- `analysis/stage1_paired_overhead_breakdown_20261003.md`
- `analysis/stage1_paired_cache_epoch_production_20261003_report.md`

## 7. Fresher cache wins at the same reuse budget

- Start from the official model’s actual unforwarded layer-2 slots. Give both new rankings exactly the same per-query retention count and static-minus-attention pool.
- Every source has known reset and query lineage and exact native cache bytes. The full-fresh target is used only after ranking.
- The mean is an equal-weight average over the nine query means. Value error fell in eight queries and tied in the first, when all candidates had the same age.
- All 1,010 eligible official-pool observations retained their original patch under the geometry check. The gain here comes from source freshness. The candidate never changes the actual rollout.

**Evidence**

- `runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json`
- `https://arxiv.org/abs/2502.02175`

## 8. Wrist geometry was faster than DIS-FAST

- DIS is published RGB optical flow. Geometry uses the recorded metric depth and pose. Both map backward, into the same previous cache, with same-position fallback.
- Every method is scored on all 2,304 target slots against fresh layer-2 values. DIS moved 1,432 values, geometry moved 834. The geometry p95 was 1.304 and DIS was 1.301.
- The timing begins with captured, calibrated inputs and includes assignment. DIS timing includes grayscale conversion and optical flow. There were 288 paired timings.
- Geometry had lower error in three of nine queries. A geometry speed win is supported on this component. DIS won on mean fidelity.

**Evidence**

- `runs/georeuse-wrist-dis-20261202T1541Z/result.json`
- `https://arxiv.org/abs/1603.03590`

## 9. Capture and join dominate the overhead

- Left: historical instrumented buckets from 258 warmed queries. Buckets overlap and do not add up to the gap.
- Right: every verified optimization so far, about 0.07 ms per query together, about 3% of the +2.39 ms gap.
- The new static-camera shortcut matched all 18 saved replay decisions and saves 0.017 ms per query. It cannot touch capture or join.
- Micro-optimizations will not close the gap. The force-refresh capture path is the next real target.

**Evidence**

- `analysis/stage1_paired_overhead_breakdown_20261003.md`
- `runs/dec7-static-camera-replay-20261205T075819Z/result.json`

## 10. Is geometry-unsafe reuse actually harmful?

- VLA-Cache's final reuse set is what survives its own attention filter. We joined those exact token ids with geometry captured at the same query.
- Primary camera: 39 of 893 reused tokens (4.4%) were unsafe at the same position. That is close to the roughly 5% kill threshold in the plan.
- Wrist camera: 900 of 918 (98.0%) were unsafe, 455 needing transport and 445 recomputation.
- Why 4.4% and not 0% (footnote ¹): this trace ran the pinned upstream rollout, which passes the current frame as `prev_images`. VLA-Cache's pixel static test then compares each frame with itself and cannot see motion. Under the corrected cache-epoch protocol used in all 5 December runs, the share was 0 of 5,343 and 0 of 695 moved patches were reused. The 4.4% is a bookkeeping artifact, not VLA-Cache's design.
- Those same historical VLA-Cache episodes succeeded 24 of 24. Geometry-unsafe does not yet mean harmful. The camera-shift capture on the next slide tests that directly: success held.

**Evidence**

- `artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe`
- `runs/dec7-stage0-kill-test-audit-20261205T080001Z/result.json`
- `runs/dec7-natural-motion-reconcile-20261205T1400Z/README.md`

## 11. Shift made most reuse geometry-unsafe, yet success held

- This is the direct kill test the earlier version could only project. After query 1 of each episode, the agentview camera moved along world x by 3 or 5 cm with no environment reset. We logged VLA-Cache's final post-attention reused ids at the next query and joined them to geometry from both queries.
- Primary camera: 272 of 436 final reused tokens (62.4%) were geometry-unsafe at 3 cm, 280 of 430 (65.1%) at 5 cm, and 0 of 412 with no shift. The GeoReuse arm logged the same counts for the VLA-Cache selection it starts from.
- Wrist camera: 406 of 406 unsafe in every case, including the no-shift control. That is the arm's own motion, not the shift.
- Success held: full inference, VLA-Cache and GeoReuse each succeeded 4 of 4 at both shifts, and the control 4 of 4. Geometry-unsafe reuse did not cost success here.
- Unshifted queries: 0% here vs 4.4% on the previous slide. Reconciled: the 30 September trace used upstream frame bookkeeping (current frame as previous), so VLA-Cache could not see motion. With cache-epoch frames it rejected all 695 naturally moved primary patches across 48 queries.
- Scope: LIBERO-Spatial tasks 0, 1, 2 and 9, seed 7, one shift per episode, four episodes per case. Engineering run, not certification.

**Evidence**

- `runs/dec7-shift-capture-62-20261205T085159Z/result.md`
- `runs/dec7-shift-capture-62-20261205T085159Z/result.json`
- `analysis/dec7_shift_capture_chart.py`
- `runs/dec7-natural-motion-reconcile-20261205T1400Z/README.md`

## 12. Even 20 cm shifts and a 10° yaw did not cost success

- The overnight sweep asks whether larger camera changes finally cost success. After query 1 the agentview camera moved along world x by 3, 5, 10 or 20 cm, or yawed 10°, and stayed there. Full inference, VLA-Cache and GeoReuse ran on tasks 0, 1, 2 and 9.
- Right panel: VLA-Cache's final reused primary tokens geometry-unsafe at the first shifted query: 62% at 3 cm (816/1,308), 65% at 5 cm (840/1,290), 100% at 10 cm, 20 cm and the 10° yaw (1,149, 1,158, 939 tokens); 0% with no shift.
- Left panel: every episode succeeded in every arm and condition. Seeds 7, 11 and 13 replayed byte-identical rollouts (deterministic policy, same LIBERO initial state), so each cell has 4 distinct episodes (Wilson 51–100%). Pooled: 72/72 distinct episodes (95–100%), 60/60 under a shift (94–100%).
- Even fully stale primary reuse did not cost success here. The shift does change behaviour (full-inference episode lengths changed), just not the outcome.
- Latency showed no consistent arm ordering: means of condition means 173.4 ms full, 176.8 ms VLA-Cache, 174.4 ms GeoReuse, with per-condition pairs swinging about ±10 ms. Geometry tracing was on in all arms and the host load was 87/64, so this does not replace the Task C timing. Engineering run, not certification.

**Evidence**

- `runs/dec7-shift-sweep-62-20261206/result.md`
- `runs/dec7-shift-sweep-62-20261206/result.json`
- `artifacts/remote/shift-sweep-62gpu7-20261205T1400Z`
- `analysis/shift_sweep_report.py`

## 13. Live 3-arm run: GeoReuse is slower under load

- Label it first: engineering run, host load 87/64, not certification. The 75% load admission rule and gates 4, 6 and 8 were waived for this deadline.
- Full inference, official VLA-Cache and GeoReuse ran on one RTX A6000: LIBERO-Spatial tasks 0, 1, 2 and 9, seeds 7, 11 and 13, two repeats, with arm order rotated per seed block and reversed in the second repeat.
- Quality held: every arm succeeded 24 of 24. Seeds replayed identical rollouts (same episode lengths per arm), so that is 4 distinct episodes per arm repeated six times; the repeats are timing repeats.
- Speed did not. Paired over six blocks, GeoReuse was 12.6 ms per warmed query slower than VLA-Cache (5 of 6 blocks slower) and 9.3 ms slower than full inference in every block. VLA-Cache saved only 3.3 ms over full inference.
- GeoReuse's geometry runs on the CPU, so the overloaded host likely penalizes it most. The historical idle gap was +2.39 ms.
- History, formerly its own slide: in the 3 October paired cache-epoch profile on an idle host, official VLA-Cache took 205.97 ms and GeoReuse 208.36 ms per warmed query (+2.39 ms), with 24 of 24 successes each. Under today's load the gap grew to +12.6 ms.

**Evidence**

- `artifacts/remote/taskc-matched3-62gpu7-20261205T080931Z`
- `runs/dec7-taskc-matched3-20261205T084057Z/result.json`
- `analysis/stage1_paired_cache_epoch_production_20261003_report.md`

## 14. On LIBERO-Spatial, geometry-aware reuse did not pay off

- The honest conclusion. On LIBERO-Spatial, neither speed nor success shows geometry-aware reuse paying off.
- Speed: GeoReuse was +12.6 ms per query against VLA-Cache, and VLA-Cache itself was only 3.3 ms faster than full inference. Even a free geometry check could win back only a few milliseconds here.
- Success: every arm succeeded in every episode, including the overnight sweep up to 20 cm shifts and a 10° yaw, where all of VLA-Cache's primary reuse was geometry-unsafe. Seeds replay identical rollouts, so that is 4 distinct episodes per arm and condition, 72/72 pooled (Wilson 95–100%). With success at the ceiling, geometry has nothing to protect.
- Next step: harder settings where stale reuse could actually hurt success. Only there can geometry-aware reuse earn its overhead.

**Evidence**

- `runs/dec7-taskc-matched3-20261205T084057Z/result.json`
- `runs/dec7-shift-capture-62-20261205T085159Z/result.json`
- `runs/dec7-shift-sweep-62-20261206/result.json`

## 15. Backup

- Backup slides for questions about the batched copy kernel and wrist value transport.

## 16. Two kernels preserve the copy snapshot

- Reveal gather before scatter. A separate scratch snapshot preserves sources in cycles and repeated-source moves.
- The captured-cache parity check counts all six key and value tensors. Integer word transport preserves BF16 bits on Turing.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`
- `analysis/kv_batched_copy_probe.py`

## 17. The one-layer check showed no median gain

- The left and right panels use different units and scales. Do not sum them into an end-to-end latency estimate.
- Read the paired deltas as candidate minus reference. The shared-GPU copy p95 was 1.7932 ms for PyTorch and 0.0900 ms for the candidate, equal to the maximum with 12 samples.
- Peak PyTorch GPU allocation was 57.1 MiB and peak reservation was 62.0 MiB across the smoke run.

**Evidence**

- `runs/georeuse-local-2080ti-20261202T122126Z/result.json`

## 18. The copy advantage grows with active layers

- The figure isolates 27 moves and contiguous BF16. Timing includes staging, scratch allocation, both copies and GPU synchronization.
- At 30 layers the paired median delta was −0.354 ms/op. The descriptive block-bootstrap interval was −0.356 to −0.350 ms/op.
- Across all 26 cells, every byte matched. That includes repeated sources, cycles, BF16, FP32, both layouts, and two untouched layers.
- The full sweep tested 1 to 128 moves. GPU allocator peaks across the sweep were 1,368 MiB allocated and 1,470 MiB reserved.

**Evidence**

- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json`
- `analysis/georeuse_local_2080_scaling.py`

## 19. Moving wrist values helps some slots

- The comparison uses the same saved fresh V vector for both errors. Compare the previous value at the target slot with the previous value at the geometry-selected source.
- Negative bars favor transport. The mean paired change was −0.0437, but p95 error changed from 1.232 to 1.237. The largest paired increase was source slot 348 to target 299.
- The selected slots share one query. This measures V-vector fidelity and cannot establish action agreement, physical correctness, or success rates.

**Evidence**

- `runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json`
- `analysis/georeuse_wrist_value_shadow_20261202.md`
