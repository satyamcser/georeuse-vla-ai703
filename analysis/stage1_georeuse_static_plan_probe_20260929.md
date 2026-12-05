# Stage 1 Diagnostic: GeoReuse Plan on VLA-Cache Static Candidates

This diagnostic reruns the direct VLA-Cache static-patch probe with the Stage 1 GeoReuse transport/filtering planner enabled.

Scope: this is still the visual static-patch stage before full attention-filtered `task_relevant_selection`. It measures what GeoReuse would do to the official static-patch candidates using calibrated geometry correspondence.

Remote run:

`/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-static-plan-probe/libero-vla-cache-static-patch-probe/libero-spatial-task0-agentview-georeuse-plan-probe-20260929`

Local mirror:

`artifacts/remote/stage1-georeuse-static-plan-probe/libero-spatial-task0-agentview-georeuse-plan-probe-20260929`

| camera_x_shift_m | official_static_patch_% | geometry_valid_% | same_token_valid_% | GeoReuse keep/reuse_% | GeoReuse transport_% | GeoReuse recompute_% | same-token kept | transported | recompute |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 58.59 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 | 150 | 0 | 0 |
| 0.01 | 58.59 | 92.19 | 92.19 | 100.00 | 0.00 | 0.00 | 150 | 0 | 0 |
| 0.03 | 57.03 | 41.02 | 37.11 | 39.04 | 0.00 | 60.96 | 57 | 0 | 89 |
| 0.05 | 52.34 | 40.62 | 24.61 | 38.06 | 0.00 | 61.94 | 51 | 0 | 83 |

Reading:

- The Stage 1 planner is now operational on real shifted LIBERO frames.
- At `0.03-0.05 m`, it converts the Stage 0 observation into an actionable cache policy: keep about `38-39%` of official static candidates and recompute about `61-62%`.
- Transport is `0%` in this specific run because the official static selector mostly selects same-token or invalid/occluded candidates. Geometry-recoverable moved tokens still exist in the frame, so the next Stage 1 experiment should evaluate GeoReuse candidates beyond VLA-Cache's static selector.
- No GPU training was launched.

Visual summary:

`artifacts/visual_proofs/stage1_georeuse_static_plan_probe_20260929.svg`
