# Stage 0 Cache-Geometry Gap Analysis

This bridge analysis compares the official VLA-Cache reuse rate observed in the bounded OpenVLA-OFT subset against geometry-derived reuse budgets from the LIBERO camera-motion sweep.

Important limitation: this is a stress projection. VLA-Cache has not yet been instrumented on the exact perturbed camera frames. The next Stage 0 step is that direct instrumentation.

## Observed Official VLA-Cache Reuse

- With-cache episodes: `6`
- With-cache success rate: `1.000`
- Primary-token reuse: `31.96%`
- Wrist-token reuse: `33.47%`

Upstream metric definition inspected in VLA-Cache source: `num_static_tokens_primary / 256` and `num_static_tokens_wrist / 256`, accumulated per step.

## Gap Table

| camera_x_shift_m | observed_primary_reuse_% | same_image_token_safe_% | geometry_valid_upper_bound_% | geometry_recoverable_moved_token_% | image_token_false_miss_% | observed_minus_same_safe_% | status |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.00 | 31.96 | 100.00 | 100.00 | 0.00 | 0.00 | -68.04 | observed_reuse_within_same_token_safe_budget |
| 0.01 | 31.96 | 92.19 | 92.19 | 0.00 | 0.00 | -60.23 | observed_reuse_within_same_token_safe_budget |
| 0.03 | 31.96 | 37.11 | 41.02 | 3.91 | 9.52 | -5.15 | observed_reuse_within_same_token_safe_budget |
| 0.05 | 31.96 | 23.83 | 39.06 | 15.23 | 39.00 | 8.13 | observed_reuse_exceeds_same_token_safe_budget |

## Reading

- At `0.03 m`, observed VLA-Cache primary reuse (`31.96%`) is below the same-image-token safe budget (`37.11%`).
- At `0.05 m`, observed VLA-Cache primary reuse (`31.96%`) exceeds the same-image-token safe budget (`23.83%`) by `8.13` percentage points, while geometry still identifies `15.23%` moved-token reuse that image-token matching would miss.
- This is the current quantitative reason to continue with geometry-addressed reuse rather than treating token-position VLA-Cache as sufficient under viewpoint motion.
- The next direct experiment should instrument VLA-Cache on the same camera-shifted observation pairs, not only compare separate aggregate artifacts.

Machine-readable rows: `analysis/stage0_cache_geometry_gap_20260929.json`
Visual summary: `artifacts/visual_proofs/stage0_cache_geometry_gap_20260929.svg`
