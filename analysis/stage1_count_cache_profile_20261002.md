# Stage 1 Count-Cache Profile

Date: 2026-10-02

LIBERO-Spatial tasks 0,1,2,9; seeds 7,11,13; one trial each. Non-training evaluation on 143.248.201.62, physical GPU 6.

The change precomputes transport-plan action counts so summary properties do not repeatedly scan token decisions.

| Metric | Correspondence optimized | Count cache optimized |
|---|---:|---:|
| Success | 12/12 | 12/12 |
| Mean step ms | 243.87 | 259.70 |
| Mean step ms excluding task 0 | 180.16 | 194.91 |
| Primary reuse | 30.65% | 30.65% |
| Wrist reuse | 32.18% | 32.18% |
| Timing records | 156 | 156 |
| KV transport records | 9 | 9 |
| Mean KV moves requested | 30.67 | 30.67 |
| Mean KV moves applied | 30.67 | 30.67 |

| Timing bucket (ms/query) | Before | After | Change |
|---|---:|---:|---:|
| capture_frames_ms | 5.512 | 7.498 | +36.0% |
| before_get_action_ms | 6.893 | 8.816 | +27.9% |
| geometry_join_ms | 2.072 | 2.594 | +25.2% |
| correspondence_ms | 0.765 | 0.800 | +4.6% |
| kv_move_staging_ms | 0.617 | 0.649 | +5.2% |
| wrist_risk_decision_ms | 0.111 | 0.204 | +84.1% |
| model_action_ms | 550.017 | 626.521 | +13.9% |

Reported success/reuse metrics match: `True`.

Measured mean step changed by +15.83 ms (+6.5%). This profile does not demonstrate an overhead reduction or speedup. Both the geometry-join bucket and total step time increased. A controlled paired measurement is needed to distinguish a code regression from shared-host variability; this run alone cannot attribute the difference.

Separate runs on physical GPUs 7 (before) and 6 (after).
Other users' workers remained resident on this shared host.
Short profile; timing deltas do not isolate causality or establish final speedup.
Behavior equality covers logged success and rounded reuse metrics, not action tensors.
