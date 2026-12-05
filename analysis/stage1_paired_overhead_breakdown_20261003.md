# Paired Runtime Overhead Diagnosis

Source: `stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-selection-opt`. 258 aligned warmed GeoReuse queries.

| Recorded bucket | Mean ms/query |
|---|---:|
| before_get_action_ms | 5.1694 |
| capture_frames_ms | 3.8529 |
| correspondence_ms | 0.8146 |
| correspondence_summary_ms | 0.3501 |
| geometry_join_ms | 2.0411 |
| kv_move_staging_ms | 0.6012 |
| wrist_risk_decision_ms | 0.1043 |
| after_get_action_ms | 0.0097 |

Queries with staged moves: 24/258.

Next candidate: `_capture_calibrated_frames` force-refreshes observations even though
the upstream episode loop already holds the observation used to prepare policy inputs.
Verify raw RGB/depth freshness and numerical equivalence in the pinned simulator
before passing that observation into geometry capture. Keep current runtime fixed
until its active paired profile exits.

Instrumented run; component timings do not directly measure production mode.
Buckets overlap; before_get_action includes capture and correspondence.
Model-action timing contains geometry joins, risk gates, staging and KV application.
KV application has no separate timing bucket; staging is not application cost.
Components cannot be summed into a complete causal explanation of paired overhead.
