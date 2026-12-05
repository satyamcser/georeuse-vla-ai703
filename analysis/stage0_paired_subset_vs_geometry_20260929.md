# Stage 0 Pilot: VLA-Cache Paired Subset vs Geometry Diagnostics

This report combines the bounded OpenVLA-OFT/VLA-Cache subset with the existing LIBERO camera-motion oracle-geometry sweep. It is evidence for Stage 0 progress, not the final Stage 0 exit.

## Baseline Subset

- LIBERO-Spatial task ids: `0,1,2`
- Seeds: `7,13`
- Trials: one per task per seed
- Modes: no-cache full inference and official VLA-Cache
- Result: both modes reached `6/6` successes across the bounded paired subset.

| mode | episodes | successes | success_rate | mean_step_ms | mean_hz | mean_primary_reuse_% | mean_wrist_reuse_% |
|---|---:|---:|---:|---:|---:|---:|---:|
| without-cache | 6 | 6 | 1.000 | 216.6699 | 38.70 | 0.00 | 0.00 |
| with-cache | 6 | 6 | 1.000 | 248.0938 | 33.76 | 31.96 | 33.47 |

## Geometry Sweep

The geometry sweep perturbs the `agentview` camera for LIBERO-Spatial task 0 and measures token-level correspondence under known 3D camera motion.

| x_shift_m | valid_corr_% | image_token_retention_% | image_token_false_miss_% | geometry_recoverable_moved_token_% | mean_px_disp |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 100.0 | 100.0 | 0.0 | 0.0 | 0.00 |
| 0.01 | 92.2 | 100.0 | 0.0 | 0.0 | 0.83 |
| 0.03 | 41.0 | 90.5 | 9.5 | 3.9 | 2.33 |
| 0.05 | 39.1 | 61.0 | 39.0 | 15.2 | 3.82 |

## Current Reading

- Official VLA-Cache is reproducible on the bounded subset and reports about `32%` primary-token reuse and `33.5%` wrist-token reuse.
- Oracle geometry shows a clear camera-motion signal: at `0.05 m` camera shift, image-token false misses reach `39.0%`, while geometry still finds valid correspondences for `39.1%` of source tokens.
- The next Stage 0 step is direct paired-state comparison: run or instrument VLA-Cache behavior on the same camera-motion states used by the geometry sweep.
- Timing from the bounded subset is intentionally not treated as a speedup claim because the sample is small and noisy.

Visual summary: `artifacts/visual_proofs/stage0_paired_subset_vs_geometry_20260929.svg`
