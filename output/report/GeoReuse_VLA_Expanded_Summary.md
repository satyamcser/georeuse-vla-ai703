# GeoReuse VLA expanded evaluation

**Batching helps when the copy touches a deep cache.** On the shared RTX 2080 Ti, the 30-layer BF16 copy with 27 moves fell from **0.547 ms to 0.194 ms** at the median, a **2.82×** component speedup. At one active layer, the same 27-move configuration increased from 0.058 ms to 0.064 ms. Across 26 configurations, both implementations produced byte-identical caches before and after timing and preserved the two inactive layers.

## What the experiments establish

| Question | Evidence | Result |
| --- | --- | --- |
| Did geometry deferral change decisions? | Ten saved queries, 18 per-camera decisions | Exact parity. Both paths computed 18 correspondences. |
| How does copy speed scale? | 26 configurations, 64 paired timings each | Batched copy had a lower median in 24 configurations. Both slower cases used one active layer, with 1 or 27 moves. Depth, move count, layout, and dtype changed the size of the gain. |
| Did selected wrist transports improve numerical fidelity? | 27 eligible layer-2 value moves in one real captured query | 17 improved, 10 regressed. Mean relative L2 fell from 0.939 to 0.896. The largest paired regression was +0.575. |
| Can copy batching explain the full historical gap? | 258 warmed historical queries, 24 with staged moves | The cross-run scenario estimates **0.031 ms/query** of copy savings versus the historical **+2.39 ms/query** deficit. |

## Interpretation

The GPU sweep used synthetic capacity-matched tensors, eight warmup pairs per cell, and eight blocks of eight alternated timing pairs. Wall time included index setup, scratch allocation, copies and synchronization. RustDesk shared the device. The wrist-value analysis used old and fresh decoder values from the same saved task 0 episode and included every selected move that passed the source checks. The 27 slots share one query and are descriptive observations.

Under the earlier instrumented profile's move frequency, closing the historical gap through copies alone would require a saving of **25.72 ms on each move-bearing query**. Weighting the local 30-layer median paired savings by the historical 24-, 32-, and 36-move bins yields approximately **1.3% of the gap**. This calculation combines a shared-GPU microbenchmark and a separate instrumented policy run. Its value is in scaling the expected opportunity, rather than measuring a policy speedup.

The earlier production profile recorded 24/24 successes per condition. The current evidence supports keeping the batched candidate isolated, measuring geometry and model-query overhead under the same boundary, and checking wrist-tail behavior before wider deployment. No new policy actions or task-success measurements were collected in the expanded local study.

- [GPU scaling cases and paired timing samples](../../runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json)
- [Wrist value shadow, all eligible targets](../../runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json)
- [Predeclared value-shadow method](../../analysis/georeuse_wrist_value_shadow_20261202.md)
- [Historical profile aggregation and overlap limits](../../analysis/stage1_paired_overhead_breakdown_20261003.md)
