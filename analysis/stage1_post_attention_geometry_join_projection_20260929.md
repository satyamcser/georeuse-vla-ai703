# Stage 1 Projection: Post-Attention VLA-Cache Tokens vs Geometry

This joins real primary-stream VLA-Cache token ids that survived `task_relevant_selection` with the existing calibrated `agentview` camera-shift geometry correspondences.

Important limitation: this is a stress projection. The post-attention token ids come from a real rollout trace, while the geometry correspondences come from the separate camera-shift probe. The next step is same-frame RGB-D capture during the traced rollout.

| camera_x_shift_m | traced calls | post-attention candidates | GeoReuse keep_% | transport_% | recompute_% | same-token kept | transported | recompute |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 9 | 89.11 | 100.00 | 0.00 | 0.00 | 89.11 | 0.00 | 0.00 |
| 0.01 | 9 | 89.11 | 90.57 | 0.00 | 9.43 | 80.78 | 0.00 | 8.33 |
| 0.03 | 9 | 89.11 | 28.70 | 1.13 | 71.30 | 24.33 | 1.00 | 63.78 |
| 0.05 | 9 | 89.11 | 23.79 | 12.42 | 76.21 | 10.00 | 11.00 | 68.11 |

## Reading

- At zero shift, all post-attention primary candidates are geometry-safe same-token reuse.
- At `0.03-0.05 m`, the same post-attention candidate budget becomes heavily geometry-filtered in the camera-motion stress projection.
- This completes the software bridge from official attention-filtered VLA-Cache ids to GeoReuse keep/transport/recompute decisions.
- The direct result still requires capturing RGB-D/camera pose at the same cached-query frames in the rollout.

Machine-readable summary: `analysis/stage1_post_attention_geometry_join_projection_20260929.json`
Visual summary: `artifacts/visual_proofs/stage1_post_attention_geometry_join_projection_20260929.svg`
