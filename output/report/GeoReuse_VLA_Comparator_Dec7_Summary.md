# GeoReuse VLA comparative evaluation

Two comparisons use a published reference method and a fixed denominator. Both are offline component tests on one captured OpenVLA-OFT LIBERO-Spatial task 0, seed 7 episode. They add no policy rollouts.

| Benchmark | Reference | Candidate | Result |
| --- | --- | --- | --- |
| Primary cache fidelity, 603 retained layer-2 slots per arm across nine queries | Observed VLA-Cache | Age-only ranking, or geometry plus age | Query-weighted mean value relative L2 fell **30.2%**, from 0.5133 to 0.3583. Mean key error fell **31.2%**. Both rankings chose the same slots. |
| Wrist mapping, 2,304 target slots across nine pairs | OpenCV DIS-FAST | Calibrated GeoReuse | Geometry mapped **1.50× faster** from pre-captured inputs, 0.920 vs 1.384 ms median over 288 paired timings. DIS preserved values better on average, with relative L2 0.8534 vs 0.8627. |
| RTX 2080 Ti cache-copy scaling, contiguous BF16 | Per-layer PyTorch copy | Two-kernel batched copy | **2.82×** speedup at 30 layers and 27 moves. Exact parity in all 26 configurations. At historical staged move frequency, modeled savings were 0.031 ms/query. |

## What changed

The freshness rule prioritizes recently computed entries within the recorded VLA-Cache static-minus-attention pool. It changed 337 retained slots and lowered their mean age from 3.32 to 1.24 queries. Mean value error improved in eight queries and tied in one. The official run, same-position cache bytes and fresh targets are individually pinned. Both freshness arms use exact native addresses and apply the same per-query reuse count.

The wrist comparison uses DIS-FAST optical flow on RGB and GeoReuse correspondence on the same frames' metric depth and pose. Both fall back to the previous same-position value when their mapping is invalid. Geometry used that fallback on 1,464 slots versus 211 for DIS. Mean fidelity favors DIS on this capture, despite geometry's speed advantage. The two methods have different sensing inputs and the timed interval starts after capture and calibration.

Cache snapshots came from the original trajectory. Alternate selections never feed forward into later queries. The matched policy comparison, including the historical +2.39 ms/query gap at 24/24 successes per arm, remains open.

- [VLA-Cache paper and methods](https://arxiv.org/abs/2502.02175) and [fixed-budget protocol](../../analysis/georeuse_equal_budget_vla_cache_protocol_20261202.md)
- [DIS paper](https://arxiv.org/abs/1603.03590) and [wrist mapping protocol](../../analysis/georeuse_wrist_dis_protocol_20261202.md)
- [Exact VLA-Cache comparator results](../../runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json)
- [DIS and GeoReuse wrist mapping results](../../runs/georeuse-wrist-dis-20261202T1541Z/result.json)
- [RTX 2080 Ti copy scaling data](../../runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json)

## Added 5 December 2026

| Check | Result | Status |
| --- | --- | --- |
| VLA-Cache final reuse vs same-frame geometry, task 0 seed 7, ten queries | Primary 39/893 (4.4%) unsafe at the same token. Wrist 900/918 (98.0%) unsafe. | Measured. The same episodes succeeded 24/24, so harm is not shown. |
| Camera-shift projection, post-attention ids joined to shift geometry | 3 cm 404/802 (50.4%), 5 cm 521/802 (65.0%) unsafe after the 180-degree rotation fix (previously 72.7% and 88.8%). | Projection only, superseded by the measured shift capture below. |
| Static-camera shortcut, saved 10-query replay | All 18 decisions and moves identical. Saves 0.017 ms per primary call. No change to capture (3.85 ms) or join (2.04 ms). | Measured, default off. |
| Camera-shift capture, VLA-Cache's final reused ids at the first query after one agentview shift, tasks 0/1/2/9, seed 7 | Primary unsafe 272/436 (62.4%) at 3 cm and 280/430 (65.1%) at 5 cm, 0/412 with no shift. Wrist 406/406 in every case, including the no-shift control. Success 4/4 for full, VLA-Cache and GeoReuse at both shifts. | Measured, engineering run, not certification. |
| Task C live 3-arm run, one RTX A6000, tasks 0/1/2/9 × seeds 7/11/13 × 2 repeats | All arms 24/24. Paired means: GeoReuse − VLA-Cache +12.6 ms (5 of 6 blocks slower), VLA-Cache − full −3.3 ms, GeoReuse − full +9.3 ms. | Engineering run, host load 87/64, not certification. |

**Overnight camera-shift size sweep (6 Dec run).** Full inference, VLA-Cache and GeoReuse were run with the agentview translated by 0, 3, 5, 10 or 20 cm, or yawed 10°, once after query 1. Tasks 0/1/2/9, seeds 7/11/13, one RTX A6000, host load 87/64, engineering run, not certification.

- **Geometry-unsafe share:** VLA-Cache's final primary reuse at the first shifted query was 62.4% unsafe at 3 cm and 65.1% at 5 cm. It was 100% at 10 cm, 20 cm and the 10° yaw, and 0% with no shift.
- **Success:** every episode succeeded in every arm and condition.
- **Seeds:** seeds 7/11/13 replayed byte-identical rollouts, so each arm and condition has 4 distinct episodes (Wilson 51–100%). Pooled: 72/72 distinct episodes (95–100%), and 60/60 under a shift (94–100%). Task C's 24/24 per arm is likewise 4 distinct episodes repeated for timing.
- **Latency:** no consistent arm ordering.

[Sweep results](../../runs/dec7-shift-sweep-62-20261206/result.md)

**Conclusion.** On LIBERO-Spatial neither speed nor success shows geometry-aware reuse paying off. GeoReuse was 12.6 ms per query slower than VLA-Cache, and VLA-Cache saved only 3.3 ms over full inference. Every arm succeeded in every episode, even under 20 cm shifts and a 10° yaw that made all of VLA-Cache's primary reuse geometry-unsafe. The next step is a harder setting where stale reuse could actually hurt success.

**Reconciled: 4.4% vs 0%.** On unshifted queries the primary unsafe share was 0% (0/5,343) in the shift capture but 4.4% (39/893) in the 30 September trace. The 30 September run used the pinned upstream rollout, which passes the current frame as VLA-Cache's previous frame, so its pixel static test compared each frame with itself and could not see motion: 39 of 157 moved patches were reused. The 5 December runs use cache-epoch frames, and VLA-Cache rejected all 695 moved patches. Static ids were not logged in either run, so this rests on source code and counts. [Reconciliation](../../runs/dec7-natural-motion-reconcile-20261205T1400Z/README.md)

- [Kill-test audit](../../runs/dec7-stage0-kill-test-audit-20261205T080001Z/README.md)
- [Static-camera replay](../../runs/dec7-static-camera-replay-20261205T075819Z/README.md)
- [Camera-shift capture](../../runs/dec7-shift-capture-62-20261205T085159Z/result.md)
- [Task C 3-arm run](../../runs/dec7-taskc-matched3-20261205T084057Z/result.md)
