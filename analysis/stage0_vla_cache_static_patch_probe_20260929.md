# Stage 0 Direct Probe: VLA-Cache Static Patches vs Geometry

This report directly probes the official VLA-Cache visual static-patch selector, `find_static_patches`, on the same LIBERO camera-shifted frame pairs used by the geometry correspondence sweep.

Scope: this measures the official visual static-patch stage before task-attention filtering. It is direct shifted-frame evidence, but it is not yet the full model-cache attention-filtered path.

Artifact root: `artifacts/remote/libero-vla-cache-static-patch-probe/libero-spatial-task0-agentview-vla-cache-static-probe-20260929`

| camera_x_shift_m | official_static_patch_% | geometry_valid_% | same_token_valid_% | selected_same_token_precision_% | selected_moved_or_invalid_% | selected_invalid_count | selected_moved_count |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 58.59 | 100.00 | 100.00 | 100.00 | 0.00 | 0 | 0 |
| 0.01 | 58.59 | 92.19 | 92.19 | 100.00 | 0.00 | 0 | 0 |
| 0.03 | 57.81 | 39.84 | 35.94 | 39.19 | 60.81 | 90 | 0 |
| 0.05 | 53.12 | 38.67 | 24.22 | 38.97 | 61.03 | 82 | 1 |

## Reading

- At `0.00 m` and `0.01 m`, selected static patches are geometry-safe in this scene: selected same-token precision is `100%`.
- At `0.03 m`, the official static selector still marks `57.81%` of tokens static, but selected same-token precision drops to `39.19%`; `60.81%` of selected patches are moved or invalid under geometry.
- At `0.05 m`, it still marks `53.12%` static, while selected same-token precision remains only `38.97%`; `61.03%` of selected patches are moved or invalid.
- This directly supports the GeoReuse premise at the visual-static stage: image similarity alone can over-select reusable tokens under camera motion, while geometry identifies which tokens remain physically valid or need transport.

Machine-readable summary: `analysis/stage0_vla_cache_static_patch_probe_20260929.json`
Visual summary: `artifacts/visual_proofs/stage0_vla_cache_static_patch_probe_20260929.svg`
