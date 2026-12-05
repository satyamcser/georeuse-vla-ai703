# Stage 0 Refinement Report: GeoReuse-VLA

Date: 29 September 2026

Status: Stage 0 complete.

## Verdict

Stage 0 validates the core GeoReuse-VLA premise:

VLA-Cache style image-position reuse is reproducible and useful as a baseline, but under camera motion it can over-select visually static patches that are not physically same-token safe. Geometry provides the missing correspondence signal needed to decide which cache entries remain valid, which should move to a new token address, and which should be recomputed.

This is not a scope reduction. The original full project remains intact. The Stage 0 refinement is that Stage 1 should prioritize geometry-aware cache transport/filtering on top of strong OpenVLA-OFT/VLA-Cache baselines, then scale to additional model families and simulators.

## Evidence Summary

| Evidence item | Artifact | Result |
|---|---|---|
| Synthetic premise and coherence tests | `runs/stage0-*`, tests | Geometry-addressed reuse beats image-token reuse under controlled ego-motion and coherence checks. |
| LIBERO calibrated RGB-D and camera perturbation | `libero-render-smoke`, `libero-camera-motion-*` | Real simulator RGB-D, metric depth, camera calibration, and camera-shift correspondence work on the lab GPU server. |
| Official OpenVLA-OFT/VLA-Cache smoke | `stage0-openvla-vla-cache-smoke` | No-cache and VLA-Cache both load the real checkpoint and succeed on task 0. |
| Bounded paired baseline subset | `stage0-openvla-vla-cache-paired-subset` | `12/12` successes across tasks `0,1,2`, seeds `7,13`; VLA-Cache reports `31.96%` primary-token and `33.47%` wrist-token reuse. |
| Cache-geometry gap bridge | `analysis/stage0_cache_geometry_gap_20260929.md` | At `0.05 m` camera shift, observed primary reuse `31.96%` exceeds same-token safe budget `23.83%` by `8.13` points, while geometry exposes `15.23%` moved-token reuse. |
| Direct VLA-Cache static-patch probe | `analysis/stage0_vla_cache_static_patch_probe_20260929.md` | At `0.03-0.05 m`, official static selection remains `53-58%`, but geometry-safe precision drops to about `39%`. |

## Direct Probe Result

The direct probe ran the official VLA-Cache visual static-patch selector, `find_static_patches`, on the same LIBERO camera-shifted frame pairs used by the geometry sweep.

| camera_x_shift_m | official_static_patch_% | geometry_valid_% | same_token_valid_% | selected_same_token_precision_% | selected_moved_or_invalid_% |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 58.59 | 100.00 | 100.00 | 100.00 | 0.00 |
| 0.01 | 58.59 | 92.19 | 92.19 | 100.00 | 0.00 |
| 0.03 | 57.81 | 39.84 | 35.94 | 39.19 | 60.81 |
| 0.05 | 53.12 | 38.67 | 24.22 | 38.97 | 61.03 |

Interpretation:

- At small camera shifts, the official static-patch selector is geometry-safe in this scene.
- At `0.03 m` and `0.05 m`, the selector still marks more than half of patches static.
- At those shifts, only about `39%` of selected static patches are same-token geometry-safe.
- Therefore, image similarity alone is not sufficient for robust reuse under viewpoint motion.

## Stage 0 Decision

Stage 0 passes.

The project should proceed to Stage 1 with the following refined implementation target:

1. Keep official full inference and VLA-Cache as first-class baselines.
2. Add GeoReuse as a geometry-aware cache layer that transports or filters reusable visual tokens using calibrated RGB-D correspondence.
3. Treat same-image-token reuse as a special case of geometry reuse, not as the default authority.
4. Preserve the full original scope: OpenVLA-OFT first, then OpenPI pi0.5 and GR00T N1.7, with LIBERO and SimplerEnv/ManiSkill expansion.

## Limitations

- The direct shifted-frame VLA-Cache probe covers the official visual static-patch selector before task-attention filtering.
- The full attention-filtered `task_relevant_selection` path remains a Stage 1 instrumentation target.
- The paired OpenVLA-OFT/VLA-Cache subset is intentionally bounded and is not a final latency or success-rate claim.
- Full-suite LIBERO-Spatial and broader simulator evaluations still need runtime estimates and approval if they exceed one hour.

## Stage 1 Entry Plan

Stage 1 should start with:

1. Implement a GeoReuse candidate policy for OpenVLA-OFT visual tokens using the current calibrated correspondence code.
2. Add an attention-filtered VLA-Cache instrumentation path that logs selected static patches after `task_relevant_selection`.
3. Run paired task subsets comparing full inference, official VLA-Cache, image-token reuse, oracle geometry, and GeoReuse.
4. Expand from task 0 camera perturbation to multiple LIBERO-Spatial tasks and seeds.
5. Produce confidence intervals or clearly labeled pilot intervals before making success/latency claims.

## Key Artifacts

- `analysis/stage0_paired_subset_vs_geometry_20260929.md`
- `analysis/stage0_cache_geometry_gap_20260929.md`
- `analysis/stage0_vla_cache_static_patch_probe_20260929.md`
- `artifacts/visual_proofs/stage0_paired_subset_vs_geometry_20260929.svg`
- `artifacts/visual_proofs/stage0_cache_geometry_gap_20260929.svg`
- `artifacts/visual_proofs/stage0_vla_cache_static_patch_probe_20260929.svg`

No GPU training was launched during Stage 0.
