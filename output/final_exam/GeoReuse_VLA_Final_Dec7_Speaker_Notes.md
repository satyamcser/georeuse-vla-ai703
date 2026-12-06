# GeoReuse VLA, final Dec 7 deck: script and Q&A

10-minute talk, 13 main slides, about 1301 spoken words (~130 words per minute). Slides after "Backup" are for questions only.

## 1. Geometry-aware KV reuse

[0:15, cumulative 0:15]
Good afternoon. I'm Satyam Mishra. This talk asks one question. Can depth and camera pose make KV-cache reuse in a robot policy safer and faster? I'll give you the answer first, then the evidence.

Sources
artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528
runs/georeuse-local-2080ti-20261202T122126Z/result.json

## 2. Bottom line: geometry-aware reuse did not pay off

[0:50, cumulative 1:05]
Here is the bottom line. On LIBERO-Spatial, geometry-aware reuse did not pay off. In a live three-arm run, GeoReuse was 12.6 milliseconds per query slower than VLA-Cache. And VLA-Cache itself saved only 3.3 milliseconds over full inference. So there was very little time to win back. On success, every arm completed every episode. That held even when we moved the camera by 20 centimetres and every reused primary token was geometry-unsafe. So the components work in isolation, but end to end this benchmark left nothing to win. These are engineering runs on a loaded host, not certification. But the direction matched our earlier idle-host measurements.

## 3. Pixel-keyed reuse breaks when the camera moves

[1:10, cumulative 2:15]
First, the problem. A vision-language-action model like OpenVLA-OFT encodes two camera images into 512 visual tokens every query, then runs a 7-billion-parameter decoder over them. On our A6000 that is about 160 to 175 milliseconds per query. VLA-Cache saves work by reusing the cached keys and values of image patches that look unchanged. It keeps patches whose pixels match the previous frame, and drops the ones the text attends to most. But it keys reuse by pixel position. When the camera moves, the same pixel shows a different surface. The wrist camera moves every step, and a shifted head camera does too. In our earlier trace, 98 percent of the wrist tokens VLA-Cache reused were geometry-unsafe. Our idea: key reuse by the 3D surface a token shows, not by its pixel position. If the surface is still visible, we can reuse it, even at a new position.

## 4. GeoReuse architecture, per query

[1:25, cumulative 3:40]
This is the GeoReuse pipeline, per query. Step one, capture RGB, depth, intrinsics and camera pose, and bind them to the query and to the cache epoch, so geometry and cache always refer to the same frame. Then we back-project each pixel to 3D, re-project it into the cached frame's camera, and map it onto the 16 by 16 token grid. Next, a validity check. Depth must agree within 3 centimetres, and two sources may not land on one target. Each token then gets a decision. Reuse it in place, transport its keys and values from where the surface used to be, or recompute. A wrist-risk guard falls back to plain VLA-Cache when the wrist view changes too much. Finally, the GPU gathers and scatters the moved keys and values, and the decoder runs on the merged cache. Note the colours. Blue runs on the host CPU, green on the GPU. Almost all the overhead is on the CPU side: 3.85 milliseconds for capture and 2.04 for the join. Remember those two numbers. They come back when we talk about cost.

## 5. What is new, and what is not

[0:55, cumulative 4:35]
What is new, stated modestly. First, validity is decided per token by depth and pose, not by pixel similarity. Second, cached keys and values can be moved to the token where their surface now appears. Third, a frame contract that ties geometry to the cache epoch. It exposed that upstream VLA-Cache compares each frame with itself. And fourth, a freshness ranking inside VLA-Cache's own budget. What is not new: VLA token caching, depth-aware VLA acceleration, position-independent KV reuse, and geometry-aware policies. Our claim is a measured systems study, not a new policy. We wanted to know where geometry-addressed reuse helps a VLA, and where it does not. That question has a useful answer even when the result is negative.

## 6. Four questions

[0:25, cumulative 5:00]
The rest of the talk answers four questions. One, can geometry tell which cached tokens are still valid? Two, can we reuse better at the same budget? Three, is it cheap enough? And four, does it change task outcomes? The short answers are on the slide: yes, yes for fidelity, no, and no.

## 7. Shift made most reuse geometry-unsafe, yet success held

[0:45, cumulative 5:45]
Question one. We moved the head camera once, after the second query, and logged exactly which tokens VLA-Cache reused next. At 3 centimetres, 62 percent of its reused primary tokens were geometry-unsafe. At 5 centimetres, 65 percent. With no shift, zero. The wrist was 100 percent unsafe in every case, because it moves with the arm. These are not projections. They are VLA-Cache's real final reuse sets, joined with geometry captured at the same query. So geometry clearly detects stale reuse. And yet, all three arms still succeeded in every episode. Detecting staleness is not the same as preventing failure.

Sources
runs/dec7-shift-capture-62-20261205T085159Z/result.md
runs/dec7-shift-capture-62-20261205T085159Z/result.json
analysis/dec7_shift_capture_chart.py
runs/dec7-natural-motion-reconcile-20261205T1400Z/README.md

## 8. What geometry sees as the robot moves

[0:45, cumulative 6:30]
This replay shows why the no-shift number is zero. Green squares are tokens VLA-Cache reused, and geometry agrees they are still valid. Watch the arm move. The reused tokens stay on the background and never sit on the arm. With correct frame bookkeeping, VLA-Cache's own pixel test already avoids moving parts. An earlier trace showed 4.4 percent unsafe only because upstream code compared each frame with itself. On the right is the wrist camera. Each line shows where a surface moved between two queries. Almost nothing stays in place, which is why the wrist needs transport or recomputation.

## 9. Fresher cache wins at the same reuse budget

[0:45, cumulative 7:15]
Question two: can we reuse better at the same budget? We kept VLA-Cache's exact number of reused slots and only changed which ones, preferring recently computed entries. Mean value error fell 30 percent, from 0.51 to 0.36, and key error fell 31 percent. Geometry and age-only ranking chose the same slots, so the gain comes from freshness. In eight of nine queries the error went down, and the first query tied. The caveat: one episode, offline, and fidelity, not success. So this is a promising signal, not a result we can generalise yet.

Sources
runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json
https://arxiv.org/abs/2502.02175

## 10. Live 3-arm run: GeoReuse is slower under load

[0:55, cumulative 8:10]
Question three: is it cheap enough? No. We ran all three arms live on one A6000: four tasks, three seeds, two repeats, in rotated order. Everything succeeded. But GeoReuse was 12.6 milliseconds per query slower than VLA-Cache, and VLA-Cache was only 3.3 milliseconds faster than full inference. The host was heavily loaded, and our geometry runs on the CPU, so load likely hurts us most. On an idle host in October the gap was 2.39 milliseconds. Either way, the room to win is only a few milliseconds. And our verified optimisations, such as the batched copy kernel at 2.82 times faster, add up to only about 0.07 milliseconds per query. Micro-optimisation cannot close this gap. Only a cheaper capture path could.

Sources
artifacts/remote/taskc-matched3-62gpu7-20261205T080931Z
runs/dec7-taskc-matched3-20261205T084057Z/result.json

## 11. Even 20 cm shifts and a 10° yaw did not cost success

[0:50, cumulative 9:00]
Question four: does any of this change task outcomes? Overnight we swept the camera change: 3, 5, 10 and 20 centimetres, and a 10-degree yaw. At 10 centimetres and beyond, every token VLA-Cache reused on the head camera was geometry-unsafe. Still, every arm succeeded in every episode. One honest caveat. Our three seeds replay identical rollouts, so each cell is four distinct episodes. Pooled, that is 72 of 72, with a Wilson interval of 95 to 100 percent. The camera change did alter behaviour: episode lengths changed with the shift. It just never changed the outcome. So on this benchmark, stale reuse does not hurt, and geometry has nothing to protect.

Sources
runs/dec7-shift-sweep-62-20261206/result.md
runs/dec7-shift-sweep-62-20261206/result.json
artifacts/remote/shift-sweep-62gpu7-20261205T1400Z
analysis/shift_sweep_report.py

## 12. What we achieved, and what is left

[0:40, cumulative 9:40]
What we achieved: an exact batched KV copy, geometry validity and transport running inside a live OpenVLA-OFT loop, a measured shift test and a six-condition sweep, the 4.4 versus 0 explanation, and reproducible scripts with hashes. What is left: more initial states and harder suites such as LIBERO-Long, a faster capture path, re-rotating moved keys for RoPE, a learned staleness predictor, and timing on an idle host. The most important item is the first one. We need a benchmark where VLA-Cache actually fails.

## 13. On LIBERO-Spatial, geometry-aware reuse did not pay off

[0:25, cumulative 10:05]
To conclude. Geometry does detect stale reuse very well. But on LIBERO-Spatial, stale reuse never cost success, and there were only milliseconds to save. The next step is a setting where stale reuse actually hurts, and where the vision part dominates latency. Only there can geometry earn its overhead. Thank you, I'm happy to take questions.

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

Sources
runs/dec7-taskc-matched3-20261205T084057Z/result.json
runs/dec7-shift-capture-62-20261205T085159Z/result.json

## 14. Backup

Backup slide for questions.

## 15. KV cache and attention in one slide

Backup slide for questions.

## 16. RoPE: why moved keys need re-rotation

Backup slide for questions.

## 17. Projection math

Backup slide for questions.

## 18. VLA-Cache selection details

Backup slide for questions.

## 19. Wilson intervals and deterministic seeds

Backup slide for questions.

## 20. Experimental setup

Backup slide for questions.

## 21. Is geometry-unsafe reuse actually harmful?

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

## 22. Wrist geometry was faster than DIS-FAST

Notes
DIS is published RGB optical flow. Geometry uses the recorded metric depth and pose. Both map backward, into the same previous cache, with same-position fallback.
Every method is scored on all 2,304 target slots against fresh layer-2 values. DIS moved 1,432 values, geometry moved 834. The geometry p95 was 1.304 and DIS was 1.301.
The timing begins with captured, calibrated inputs and includes assignment. DIS timing includes grayscale conversion and optical flow. There were 288 paired timings.
Geometry had lower error in three of nine queries. A geometry speed win is supported on this component. DIS won on mean fidelity.


Sources
runs/georeuse-wrist-dis-20261202T1541Z/result.json
https://arxiv.org/abs/1603.03590

## 23. Capture and join dominate the overhead

Notes
Left panel: historical instrumented buckets from 258 warmed GeoReuse queries. Buckets overlap, so they do not add up to the gap.
Right panel: every optimization we have verified so far, measured as components on local hardware. Together they are about 0.07 ms per query, about 3% of the +2.39 ms gap.
The static-camera shortcut is new. It skips reprojection when the camera did not move, keeps the depth check, and matched all 18 saved replay decisions. It saves 0.017 ms per query and cannot touch capture or join.
The honest conclusion: micro-optimizations will not close the gap. The capture path, which force-refreshes observations, is the next real target.

Sources
analysis/stage1_paired_overhead_breakdown_20261003.md
runs/dec7-static-camera-replay-20261205T075819Z/result.json
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json

## 24. The trace left little room for copy savings

Notes
The trace contained 234 queries without staged moves, six with 24 moves, six with 32, and 12 with 36. A staged move count does not guarantee a copy was applied.
Weight the local median of the paired time savings at each positive move count by its historical frequency. The resulting 0.031 ms/query is a cross-run scenario.
The gap divided by 24/258 gives 25.72 ms of savings required per positive query. Capture and correspondence join are timing targets for a matched follow-up.


Sources
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json
analysis/stage1_paired_overhead_breakdown_20261003.md
analysis/stage1_paired_cache_epoch_production_20261003_report.md

## 25. Copy speed improves with decoder depth

Notes
Start with the hypothesis. Batching removes per-layer launch overhead, so its advantage should grow with decoder depth.
The 18 decisions come from a saved geometry replay. The 26 scaling rows use profile-matched synthetic caches, with 64 paired timings per row.
The speedup describes one copy configuration. The saved-query fidelity check asks a separate question about the contents that were moved.


Sources
runs/georeuse-local-2080ti-20261202T122126Z/result.json
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json
runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json

## 26. Two kernels preserve the copy snapshot

Notes
Reveal gather before scatter. A separate scratch snapshot preserves sources in cycles and repeated-source moves.
The captured-cache parity check counts all six key and value tensors. Integer word transport preserves BF16 bits on Turing.


Sources
runs/georeuse-local-2080ti-20261202T122126Z/result.json
analysis/kv_batched_copy_probe.py

## 27. The copy advantage grows with active layers

Notes
The figure isolates 27 moves and contiguous BF16. Timing includes staging, scratch allocation, both copies and GPU synchronization.
At 30 layers the paired median delta was −0.354 ms/op. The descriptive block-bootstrap interval was −0.356 to −0.350 ms/op.
Across all 26 cells, every byte matched. That includes repeated sources, cycles, BF16, FP32, both layouts, and two untouched layers.
The full sweep tested 1 to 128 moves. GPU allocator peaks across the sweep were 1,368 MiB allocated and 1,470 MiB reserved.


Sources
runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json
analysis/georeuse_local_2080_scaling.py

## 28. The one-layer check showed no median gain

Notes
The left and right panels use different units and scales. Do not sum them into an end-to-end latency estimate.
Read the paired deltas as candidate minus reference. The shared-GPU copy p95 was 1.7932 ms for PyTorch and 0.0900 ms for the candidate, equal to the maximum with 12 samples.
Peak PyTorch GPU allocation was 57.1 MiB and peak reservation was 62.0 MiB across the smoke run.


Sources
runs/georeuse-local-2080ti-20261202T122126Z/result.json

## 29. Moving wrist values helps some slots

Notes
The comparison uses the same saved fresh V vector for both errors. Compare the previous value at the target slot with the previous value at the geometry-selected source.
Negative bars favor transport. The mean paired change was −0.0437, but p95 error changed from 1.232 to 1.237. The largest paired increase was source slot 348 to target 299.
The selected slots share one query. This measures V-vector fidelity and cannot establish action agreement, physical correctness, or success rates.


Sources
runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json
analysis/georeuse_wrist_value_shadow_20261202.md

## 30. The historical policy gap remains open

Notes
Historical policy evidence and local component evidence answer different questions. The historical study used the cache-epoch protocol and recorded 252 and 258 warmed queries.
The three planned policy conditions are full inference, faithful official VLA-Cache, and optimized GeoReuse.
Five of eight engineering gates have passed. The live observer control, resource duration, and frozen matched protocol still need verification before that benchmark.


Sources
analysis/stage1_paired_cache_epoch_production_20261003_report.md
analysis/stage1_gate_ledger_20261201T1225Z.json

## 31. Two cameras observe the same task

Notes
Play the embedded eight-second replay. Point out that the views are 256-by-256 geometry captures and each saved query appears once in order.
The equal hold times are for presentation. They do not imply the simulator or robot moved at the playback cadence.


Sources
artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528

## 32. How geometry guides reuse

Notes
Advance through capture, projection and selection. Explain why a moving camera cannot give a reliable same-pixel correspondence by itself.
The forced refresh preserves verified geometry lineage. If capture or visibility cannot support reuse, keep the established fallback.
Deferral changes when correspondence is computed. Frame capture and retention still happen at the original query boundary.


Sources
analysis/georeuse_geometry_handoff_20261201.md
runs/georeuse-local-2080ti-20261202T122126Z/result.json
