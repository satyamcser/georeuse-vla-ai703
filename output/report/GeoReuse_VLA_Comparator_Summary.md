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
