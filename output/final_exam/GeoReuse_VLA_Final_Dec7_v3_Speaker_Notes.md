# GeoReuse VLA, final Dec 7 deck v3: script and Q&A

10-minute talk, 16 main slides, 1279 spoken words at ~130 words per minute (9:55). Slides after "Backup" are for questions only.

| # | Slide | Time | Cumulative |
|---:|---|---:|---:|
| 1 | Geometry-aware KV reuse | 0:15 | 0:15 |
| 2 | Fast control loops, mostly redundant frames | 0:45 | 1:00 |
| 3 | Prior work: reuse and pruning are keyed by pixels | 0:45 | 1:45 |
| 4 | The gap: the same pixel no longer shows the same surface | 0:45 | 2:30 |
| 5 | GeoReuse architecture, per query | 0:55 | 3:25 |
| 6 | What we contribute | 0:50 | 4:15 |
| 7 | Four questions | 0:25 | 4:40 |
| 8 | Shift made most reuse geometry-unsafe, yet success held | 0:40 | 5:20 |
| 9 | What geometry sees as the robot moves | 0:40 | 6:00 |
| 10 | Fresher cache wins at the same reuse budget | 0:35 | 6:35 |
| 11 | Live 3-arm run: GeoReuse is slower under load | 0:40 | 7:15 |
| 12 | Even 20 cm shifts and a 10° yaw did not cost success | 0:35 | 7:50 |
| 13 | Recorded today: camera moves, robot still succeeds | 0:25 | 8:15 |
| 14 | What we got: all key results | 0:35 | 8:50 |
| 15 | Novelty: claimed vs achieved | 0:30 | 9:20 |
| 16 | On LIBERO-Spatial, geometry-aware reuse did not pay off | 0:35 | 9:55 |

## 1. Geometry-aware KV reuse

[0:15, cumulative 0:15]
Good afternoon. I'm Satyam Mishra. My question: can depth and camera pose make KV-cache reuse in a robot policy safer and faster? Short answer: geometry detects stale reuse, but here it did not pay off.

Sources
artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528
runs/georeuse-local-2080ti-20261202T122126Z/result.json

## 2. Fast control loops, mostly redundant frames

[0:45, cumulative 1:00]
Why care? A robot policy runs in a closed loop. Every query, OpenVLA-OFT encodes two camera images into 512 visual tokens and runs a 7-billion-parameter decoder. On our A6000 that is about 160 to 175 milliseconds. But look at the frames. From one query to the next, the head camera barely changes. Recomputing all of it is waste. The wrist camera is different: it changes every query, because it rides on the arm. So reuse is the obvious lever, and camera motion is the obvious risk. Every query produces eight actions, so a slow query delays the whole chunk.

## 3. Prior work: reuse and pruning are keyed by pixels

[0:45, cumulative 1:45]
There is a lot of prior work on this lever. OpenVLA-OFT is the policy we accelerate. VLA-Cache, at NeurIPS 2025, reuses keys and values of image patches that look static, and recomputes the ones the instruction attends to. Others prune tokens, compress the KV cache, learn a caching policy from optical flow, or use depth to merge tokens. Kamera reuses multimodal KV across positions, but outside robotics. The common gap: reuse is keyed by the pixel position. None of them asks which 3D surface a cached token belongs to. The full references are in the backup.

## 4. The gap: the same pixel no longer shows the same surface

[0:45, cumulative 2:30]
Here is that gap in one picture. Two consecutive wrist frames. Each line shows where a surface moved between queries. Pixel-keyed reuse assumes the token at the same position still shows the same thing. Here, almost nothing stays in place. Our hypothesis: key reuse by the 3D surface instead. If depth and pose say a surface is still visible, reuse its keys and values, even at a new token position. If not, recompute. The bet is that this is both safer and cheap enough to win time back. The rest of the talk tests both halves of that bet.

## 5. GeoReuse architecture, per query

[0:55, cumulative 3:25]
This is the GeoReuse pipeline, per query. We capture RGB, depth, intrinsics and pose, bound to the query and the cache epoch. We back-project to 3D, re-project into the cached camera, and map onto the 16 by 16 token grid. A validity check requires depth to agree within 3 centimetres. Each token is then reused in place, transported from its old position, or recomputed. A wrist guard falls back to plain VLA-Cache when the wrist view changes too much. On the GPU we gather and scatter the moved keys and values, and the decoder runs on the merged cache. Blue is host CPU, green is GPU. The overhead lives on the CPU: 3.85 milliseconds for capture, 2.04 for the join.

## 6. What we contribute

[0:50, cumulative 4:15]
What we claim is new. First, validity per token from depth and pose, not pixel similarity. Second, KV transport to the token where a surface now appears. Third, a frame contract that binds geometry to the cache epoch. Fourth, a freshness ranking inside VLA-Cache's own budget. On the right is what one decision looks like on a real wrist frame: nothing can be reused in place, 122 tokens can be transported, and 134 must be recomputed. Token caching, depth-aware VLAs and positional KV reuse are not new; we build on them. Our contribution is to combine geometry with a real VLA cache and measure it honestly.

## 7. Four questions

[0:25, cumulative 4:40]
We test this with four questions. One, can geometry tell which cached tokens are still valid? Two, can we reuse better at the same budget? Three, is it cheap enough? Four, does it change task outcomes? Each has one measurement, shown in the thumbnails. The short answers: yes, partly, no, and no. Let me show you each one.

## 8. Shift made most reuse geometry-unsafe, yet success held

[0:40, cumulative 5:20]
Question one. We shifted the head camera once during the episode and logged exactly which tokens VLA-Cache reused next. At 3 centimetres, 62 percent were geometry-unsafe. At 5, 65 percent. With no shift, zero. The wrist was 100 percent unsafe throughout. So geometry clearly detects stale reuse. These are VLA-Cache's real final reuse sets, joined with geometry captured at the same query, not a projection. Yet every arm still succeeded in every episode. Detecting staleness is not the same as preventing failure.

Sources
runs/dec7-shift-capture-62-20261205T085159Z/result.md
runs/dec7-shift-capture-62-20261205T085159Z/result.json
analysis/dec7_shift_capture_chart.py
runs/dec7-natural-motion-reconcile-20261205T1400Z/README.md

## 9. What geometry sees as the robot moves

[0:40, cumulative 6:00]
These two replays show what geometry sees. Left: every head-camera token VLA-Cache reused is green, 603 of 603 safe. They stay on the background and never on the moving arm. An earlier trace showed 4.4 percent unsafe only because upstream code compared each frame with itself. With correct frame bookkeeping, VLA-Cache's own pixel test already avoids moving parts of the head view. Right: the wrist view, where surfaces move every query. Almost nothing stays in place, so the wrist needs transport or recomputation.

## 10. Fresher cache wins at the same reuse budget

[0:35, cumulative 6:35]
Question two: can we reuse better at the same budget? We kept VLA-Cache's exact number of reused slots and preferred fresher entries. Mean value error fell 30 percent and key error 31 percent, better in eight of nine queries. Geometry and age-only ranking chose the same slots, so the gain comes from freshness, not from geometry. Caveat: one episode, offline, fidelity rather than success. A held-out episode is the next check.

Sources
runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json
https://arxiv.org/abs/2502.02175

## 11. Live 3-arm run: GeoReuse is slower under load

[0:40, cumulative 7:15]
Question three: is it cheap enough? No. Live, on one A6000, with four tasks and all three arms, everything succeeded. But GeoReuse was 12.6 milliseconds per query slower than VLA-Cache, and VLA-Cache saved only 3.3 milliseconds over full inference. The host was heavily loaded, which likely hurts our CPU-side geometry most. On an idle host the gap was 2.39. Either way, there were only a few milliseconds to win. Our verified optimisations add up to about 0.07 milliseconds per query, so micro-optimisation cannot close the gap. Only a cheaper capture path could.

Sources
artifacts/remote/taskc-matched3-62gpu7-20261205T080931Z
runs/dec7-taskc-matched3-20261205T084057Z/result.json

## 12. Even 20 cm shifts and a 10° yaw did not cost success

[0:35, cumulative 7:50]
Question four: does it change outcomes? We swept the camera change up to 20 centimetres and a 10-degree yaw. Beyond 10 centimetres, every token VLA-Cache reused on the head camera was unsafe. Still, every arm succeeded. Our seeds replay identical rollouts, so each cell is four distinct episodes; pooled, 72 of 72, a Wilson interval of 95 to 100 percent. On this benchmark, stale reuse does not hurt, so geometry has nothing to protect.

Sources
runs/dec7-shift-sweep-62-20261206/result.md
runs/dec7-shift-sweep-62-20261206/result.json
artifacts/remote/shift-sweep-62gpu7-20261205T1400Z
analysis/shift_sweep_report.py

## 13. Recorded today: camera moves, robot still succeeds

[0:25, cumulative 8:15]
Here is what that looks like. Three rollouts we recorded today, same task and seed. Left, no shift. Middle, the camera moves 20 centimetres. Right, it turns 10 degrees. From query two, every token VLA-Cache reuses on the head camera is geometry-unsafe: 99 of 99, and 77 of 77. And all three still finish the task.

Sources
artifacts/remote/shift-record-62gpu7-20261206T1350Z
analysis/dec7_shift_rollout_video.py

## 14. What we got: all key results

[0:35, cumulative 8:50]
Here is everything we got, with conditions and sample sizes. Component wins: an exact batched KV copy, 2.82 times faster at 30 layers. Wrist mapping 1.5 times faster than optical flow, though less accurate. Freshness lowers error by 30 percent. Geometry flags 62 to 100 percent of reuse as unsafe after a shift. And the 4.4 versus 0 percent puzzle is explained. End to end: plus 12.6 milliseconds, and 100 percent success everywhere.

## 15. Novelty: claimed vs achieved

[0:30, cumulative 9:20]
So, novelty claimed versus achieved. Per-token geometric validity: demonstrated, live. KV transport: demonstrated byte-exact, but keys are not yet re-rotated for RoPE. The frame contract: demonstrated, and it explained the 4.4 versus 0 discrepancy. Freshness: only partly, one episode offline. A speed-up or a success gain: not shown. That is the honest summary. The mechanism works, the payoff did not appear on this benchmark.

## 16. On LIBERO-Spatial, geometry-aware reuse did not pay off

[0:35, cumulative 9:55]
To conclude. Geometry detects stale reuse, but on LIBERO-Spatial stale reuse never cost success, and there were only milliseconds to save. What is left: harder suites such as LIBERO-Long and LIBERO-Plus, a faster capture path, RoPE-correct transport, and idle-host timing. The lesson is general. Before engineering a smarter cache, check that the baseline cache actually fails and that there is time left to save. Thank you, I'm happy to take questions.

Q&A PREP
Q1. Why does VLA-Cache save only 3.3 ms?
A. Full inference took 163.1 ms and VLA-Cache 159.8 ms per warmed query; it reuses roughly 35-44% of primary patches. We did not reproduce the paper's hardware, so this only bounds the room on our setup.
Q2. Isn't +12.6 ms just host load?
A. Partly, likely: load averaged 87 on 64 cores and our geometry runs on the CPU. On an idle host on 3 Oct the gap was +2.39 ms, so the sign held both times.
Q3. Why is geometry slower at all?
A. Capture costs 3.85 ms and the join 2.04 ms per query. All verified optimisations save about 0.07 ms, about 3% of the idle gap.
Q4. Four episodes per cell is tiny.
A. Yes: seeds replay identical rollouts, so each cell is 4 distinct episodes, Wilson 51-100%. Pooled 72/72 gives 95-100%, which rules out a large drop on these four tasks only.
Q5. 4.4% vs 0% unsafe: which is right?
A. Both. The 30 Sep trace used upstream bookkeeping that compares each frame with itself (39 of 157 moved patches reused). With cache-epoch frames VLA-Cache reused 0 of 695 moved patches.
Q6. Wrist is 100% unsafe yet everything succeeds?
A. Unsafe means the token's surface moved beyond 3 cm, not that it hurts the policy. The wrist moves every step; the policy is robust to stale wrist features here, and we have not separated why.
Q7. What would make geometry worthwhile?
A. A setting where VLA-Cache's success drops and GeoReuse restores it, and where reuse saves more than a few ms, e.g. longer-horizon suites or vision-dominated latency. Camera shifts up to 20 cm and 10 deg were not enough.
Q8. The freshness rule was tuned on one episode.
A. Fair. It has no tuned threshold and improved 8 of 9 queries, but a held-out episode is needed before claiming it generalises.
Q9. Is the comparison fair to VLA-Cache?
A. Published code at a490988, published thresholds, same GPU, rotated order. Cache-epoch frames make VLA-Cache's pixel test motion-aware, which helps it.
Q10. What is the contribution if the result is negative?
A. A measured negative result with its mechanism, verified components (2.82x exact copy, 1.50x faster wrist mapping than DIS-FAST), and the upstream frame-bookkeeping finding.
Q11. If all reuse is unsafe at 20 cm and the robot succeeds, is geometry protecting anything?
A. Not on this benchmark. The shift changed behaviour (episode lengths changed) but not outcomes, so there was nothing to protect.
Q12. What exactly is new versus VLA-Cache?
A. VLA-Cache decides reuse by pixel similarity at a fixed position. We decide by depth and pose, can move KV to a new token, and bind geometry to the cache epoch. Token caching itself is not new.
Q13. Moved keys keep their old RoPE rotation. Isn't that wrong?
A. Yes. Our transport copies K and V bytes without re-rotating keys by (n-m)theta. It is listed as left; transport was rare (24 of 258 historical queries had staged moves), so it cannot explain the timing result.
Q14. Why not correct the centre crop?
A. The 0.9-area crop shifts patch centres by about 5 px at 256 px. Neither our tracer nor the projection corrects it; it would move a few boundary tokens, not the 62-100% shift results.
Q15. Why does the wrist guard fall back to VLA-Cache rather than recompute?
A. To never do worse than the baseline: if wrist correspondence is poor (valid < 50%, mean motion > 64 px, collisions > 20%), we use VLA-Cache's own decision for that query.
Q16. Which parts run on GPU?
A. Only the KV gather and scatter and the model itself. Capture, back-projection, re-projection, validity and the join run on the host CPU.

## 17. Backup

Backup slide for questions.

## 18. References

Backup slide for questions.

## 19. KV cache and attention in one slide

Backup slide for questions.

## 20. RoPE: why moved keys need re-rotation

Backup slide for questions.

## 21. Projection math

Backup slide for questions.

## 22. VLA-Cache selection details

Backup slide for questions.

## 23. Wilson intervals and deterministic seeds

Backup slide for questions.

## 24. Experimental setup

Backup slide for questions.

## 25. What we achieved, and what is left

Backup. What we achieved: an exact batched KV copy, geometry validity and transport running inside a live OpenVLA-OFT loop, a measured shift test and a six-condition sweep, the 4.4 versus 0 explanation, and reproducible scripts with hashes. What is left: more initial states and harder suites such as LIBERO-Long, a faster capture path, re-rotating moved keys for RoPE, a learned staleness predictor, and timing on an idle host. The most important item is the first one. We need a benchmark where VLA-Cache actually fails.

## 26. Bottom line: geometry-aware reuse did not pay off

Backup. Here is the bottom line. On LIBERO-Spatial, geometry-aware reuse did not pay off. In a live three-arm run, GeoReuse was 12.6 milliseconds per query slower than VLA-Cache. And VLA-Cache itself saved only 3.3 milliseconds over full inference. So there was very little time to win back. On success, every arm completed every episode. That held even when we moved the camera by 20 centimetres and every reused primary token was geometry-unsafe. So the components work in isolation, but end to end this benchmark left nothing to win. These are engineering runs on a loaded host, not certification. But the direction matched our earlier idle-host measurements.

## 27. Is geometry-unsafe reuse actually harmful?

Notes
VLA-Cache's final reuse set is what survives its own attention filter. We joined those exact token ids with geometry captured at the same query.
On the static primary camera, 39 of 893 reused tokens (4.4%) were unsafe at the same position. That is close to the roughly 5% kill threshold in our plan, so primary-camera reuse is mostly fine as VLA-Cache does it.
On the moving wrist camera, 900 of 918 (98.0%) were unsafe: 455 would need transport and 445 recomputation.
Be careful with the claim. Those same historical VLA-Cache episodes succeeded 24 of 24. Geometry-unsafe does not yet mean harmful. The camera-shift capture on the next slide tests that directly: success held.
Why 4.4% and not 0%: this trace ran the pinned upstream rollout, which passes the current frame as prev_images, so VLA-Cache's pixel static test compares each frame with itself and cannot see motion. Under the corrected cache-epoch protocol (all 5 December runs) the same share was 0 of 5,343, and 0 of 695 moved patches were reused. The 4.4% is a bookkeeping artifact, not a property of VLA-Cache's design.

Sources
artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe
runs/dec7-stage0-kill-test-audit-20261205T080001Z/result.json
runs/dec7-natural-motion-reconcile-20261205T1400Z/README.md

## 28. Wrist geometry was faster than DIS-FAST

Notes
DIS is published RGB optical flow. Geometry uses the recorded metric depth and pose. Both map backward, into the same previous cache, with same-position fallback.
Every method is scored on all 2,304 target slots against fresh layer-2 values. DIS moved 1,432 values, geometry moved 834. The geometry p95 was 1.304 and DIS was 1.301.
The timing begins with captured, calibrated inputs and includes assignment. DIS timing includes grayscale conversion and optical flow. There were 288 paired timings.
Geometry had lower error in three of nine queries. A geometry speed win is supported on this component. DIS won on mean fidelity.


Sources
runs/georeuse-wrist-dis-20261202T1541Z/result.json
https://arxiv.org/abs/1603.03590

## 29. Capture and join dominate the overhead

Notes
Left panel: historical instrumented buckets from 258 warmed GeoReuse queries. Buckets overlap, so they do not add up to the gap.
Right panel: every optimization we have verified so far, measured as components on local hardware. Together they are about 0.07 ms per query, about 3% of the +2.39 ms gap.
The static-camera shortcut is new. It skips reprojection when the camera did not move, keeps the depth check, and matched all 18 saved replay decisions. It saves 0.017 ms per query and cannot touch capture or join.
The honest conclusion: micro-optimizations will not close the gap. The capture path, which force-refreshes observations, is the next real target.

Sources
analysis/stage1_paired_overhead_breakdown_20261003.md
runs/dec7-static-camera-replay-20261205T075819Z/result.json
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json

## 30. The trace left little room for copy savings

Notes
The trace contained 234 queries without staged moves, six with 24 moves, six with 32, and 12 with 36. A staged move count does not guarantee a copy was applied.
Weight the local median of the paired time savings at each positive move count by its historical frequency. The resulting 0.031 ms/query is a cross-run scenario.
The gap divided by 24/258 gives 25.72 ms of savings required per positive query. Capture and correspondence join are timing targets for a matched follow-up.


Sources
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json
analysis/stage1_paired_overhead_breakdown_20261003.md
analysis/stage1_paired_cache_epoch_production_20261003_report.md

## 31. Copy speed improves with decoder depth

Notes
Start with the hypothesis. Batching removes per-layer launch overhead, so its advantage should grow with decoder depth.
The 18 decisions come from a saved geometry replay. The 26 scaling rows use profile-matched synthetic caches, with 64 paired timings per row.
The speedup describes one copy configuration. The saved-query fidelity check asks a separate question about the contents that were moved.


Sources
runs/georeuse-local-2080ti-20261202T122126Z/result.json
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json
runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json

## 32. Two kernels preserve the copy snapshot

Notes
Reveal gather before scatter. A separate scratch snapshot preserves sources in cycles and repeated-source moves.
The captured-cache parity check counts all six key and value tensors. Integer word transport preserves BF16 bits on Turing.


Sources
runs/georeuse-local-2080ti-20261202T122126Z/result.json
analysis/kv_batched_copy_probe.py

## 33. The copy advantage grows with active layers

Notes
The figure isolates 27 moves and contiguous BF16. Timing includes staging, scratch allocation, both copies and GPU synchronization.
At 30 layers the paired median delta was −0.354 ms/op. The descriptive block-bootstrap interval was −0.356 to −0.350 ms/op.
Across all 26 cells, every byte matched. That includes repeated sources, cycles, BF16, FP32, both layouts, and two untouched layers.
The full sweep tested 1 to 128 moves. GPU allocator peaks across the sweep were 1,368 MiB allocated and 1,470 MiB reserved.


Sources
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json
analysis/georeuse_local_2080_scaling.py

## 34. The one-layer check showed no median gain

Notes
The left and right panels use different units and scales. Do not sum them into an end-to-end latency estimate.
Read the paired deltas as candidate minus reference. The shared-GPU copy p95 was 1.7932 ms for PyTorch and 0.0900 ms for the candidate, equal to the maximum with 12 samples.
Peak PyTorch GPU allocation was 57.1 MiB and peak reservation was 62.0 MiB across the smoke run.


Sources
runs/georeuse-local-2080ti-20261202T122126Z/result.json

## 35. Moving wrist values helps some slots

Notes
The comparison uses the same saved fresh V vector for both errors. Compare the previous value at the target slot with the previous value at the geometry-selected source.
Negative bars favor transport. The mean paired change was −0.0437, but p95 error changed from 1.232 to 1.237. The largest paired increase was source slot 348 to target 299.
The selected slots share one query. This measures V-vector fidelity and cannot establish action agreement, physical correctness, or success rates.


Sources
runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json
analysis/georeuse_wrist_value_shadow_20261202.md

## 36. The historical policy gap remains open

Notes
Historical policy evidence and local component evidence answer different questions. The historical study used the cache-epoch protocol and recorded 252 and 258 warmed queries.
The three planned policy conditions are full inference, faithful official VLA-Cache, and optimized GeoReuse.
Five of eight engineering gates have passed. The live observer control, resource duration, and frozen matched protocol still need verification before that benchmark.


Sources
analysis/stage1_paired_cache_epoch_production_20261003_report.md
analysis/stage1_gate_ledger_20261201T1225Z.json

## 37. Two cameras observe the same task

Notes
Play the embedded eight-second replay. Point out that the views are 256-by-256 geometry captures and each saved query appears once in order.
The equal hold times are for presentation. They do not imply the simulator or robot moved at the playback cadence.


Sources
artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528

## 38. How geometry guides reuse

Notes
Advance through capture, projection and selection. Explain why a moving camera cannot give a reliable same-pixel correspondence by itself.
The forced refresh preserves verified geometry lineage. If capture or visibility cannot support reuse, keep the established fallback.
Deferral changes when correspondence is computed. Frame capture and retention still happen at the original query boundary.


Sources
analysis/georeuse_geometry_handoff_20261201.md
runs/georeuse-local-2080ti-20261202T122126Z/result.json
