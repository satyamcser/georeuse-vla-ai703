# Baselines

Full inference, VLA-Cache, optical-flow warp, oracle geometry, and later published baselines are integrated here without modifying their control paths.

Current Stage 0 priority:

1. Reproduce OpenVLA-OFT full inference on LIBERO-Spatial.
2. Reproduce official VLA-Cache on the same stack.
3. Compare those results against our token-position and oracle-geometry diagnostics.

Current status: Stage 0 premise validation is complete. The OpenVLA-OFT/VLA-Cache environment, checkpoint, paired smoke runs, bounded paired subset, cache-geometry bridge, and direct static-patch probe are complete. Stage 1 starts with geometry-aware OpenVLA-OFT cache transport/filtering and attention-filtered VLA-Cache instrumentation.

See `baselines/vla_cache/STAGE0_BASELINE_REPRODUCTION_PLAN.md`.

## Status (16 December 2026)

Project complete. Final results are summarised in the top-level `README.md` and on the project page: https://satyamcser.github.io/georeuse-vla-results/
