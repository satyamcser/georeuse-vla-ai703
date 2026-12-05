# GeoReuse VLA — Project Summary

## One-minute explanation

GeoReuse is a geometry-aware method for making vision-language-action (VLA) control faster. A robot policy repeatedly receives images, language, and robot state, then predicts an action. Consecutive observations are often similar, so recalculating the entire transformer every time is wasteful. GeoReuse reuses the model’s internal key-value (KV) state when the scene is still physically consistent, and recomputes when the evidence is unsafe.

The important idea is simple: image similarity alone is not enough. A small change near the robot wrist, an object boundary, or a contact event can matter more than a large change in an irrelevant background region. GeoReuse combines visual change, camera geometry, motion, wrist proximity, and boundary risk.

## What we did

- Defined a geometry-aware reuse gate for sequential VLA inference.
- Used camera/depth geometry to test whether visual tokens remain aligned after motion.
- Added risk checks for the wrist, object boundaries, motion, and stale-cache age.
- Preserved and analyzed the project’s fixed comparison evidence.
- Reconciled the runtime source composition and added focused regression tests.
- Audited isolated private checkpoint copies and documented upstream file effects.
- Attempted a real initialization-only GPU witness with zero inference and zero `get_action` calls.
- Preserved failures instead of hiding them or claiming certification prematurely.
- Added a review-upgraded paired experiment protocol that separates CPU reproducibility checks from GPU task-quality evidence.
- Ran a new CPU review validation: 39 tests and 64 subtests passed with zero failures; no GPU task result was invented when the occupancy/CPU gates blocked launch.

## Course knowledge used

The project applies the course concepts of transformer attention and KV caching, projective camera geometry, GPU memory and synchronization, profiling, reproducible systems experiments, and controlled evaluation. In plain terms, the course helped us connect a mathematical geometry check to a systems optimization problem: save computation only when the saved state still represents the same physical scene and still supports the same control decision.

The workflow is:

`observe → represent tokens and cache state → check geometry and control risk → reuse or recompute → decode action → measure success and latency`

![GeoReuse workflow diagram](figures/georeuse_workflow.png)

*Figure: the reuse gate branches to cached-state continuation only when the evidence is safe. Uncertain cases return to recomputation.*

The full architecture has five layers:

1. Observation layer: RGB, depth, camera calibration, robot state, instruction, and timestamp.
2. VLA backbone: visual and language processing with an explicit KV-cache boundary.
3. GeoReuse layer: physical correspondence, wrist-risk, boundary checks, cache age, and a fail-closed decision.
4. Action and evidence layer: action decoding plus task, timing, memory, reuse, and failure records.
5. Hardware layer: CPU preparation, one selected GPU node, pinned sources, synchronization, profiling, and GPU release.

![GeoReuse block architecture](figures/georeuse_architecture.png)

*Figure: the architecture keeps the VLA backbone separate from the GeoReuse control and evidence layer.*

## GPU and optimization view

The optimization is end-to-end. CPU setup prepares unique cache and temporary roots, validates sources, and checks ownership. The selected GPU loads the policy and runs either the reuse or recompute path. Synchronization is required before timing. The final record includes task success, latency, memory, reuse ratio, denominators, and adverse outcomes.

The latency model is:

`T_full = T_encode + T_attention + T_head`

`T_reuse = T_gate + T_transport + T_validate + (1 − r)T_recompute + T_head`

Therefore a higher reuse ratio does not automatically mean faster inference. Geometry, cache lookup, state transport, validation, and synchronization can remove the benefit. This is why the final experiment must measure the complete path on fixed hardware and fixed seeds.

![GPU execution and optimization view](figures/georeuse_gpu_pipeline.png)

*Figure: end-to-end timing includes CPU preparation, GPU selection, policy loading, gating, synchronization, measurement, and release.*

## Current result

The project has promising engineering evidence, but Stage 1 is **NOT CERTIFIED**.

The preserved 30-task comparison recorded:

| Method | Recorded result |
|---|---:|
| Official VLA-Cache reference | 30/30 |
| Simpler transport-target variant | 27/30 |
| Layer-aware KV variant | 27/30 |
| Dynamic wrist-risk variant | 30/30 |

These are preserved prior results, not a fresh certified rerun in the current pass. One real initialization-only witness completed the six required loader calls and used zero inference, but it failed closed because the live source composition and generated callable class identity did not match the declared reference. The witness also produced an upstream backup file in its private copy, so that copy is not reusable.

The new review-validation result is CPU-only: 39 focused tests and 64 subtests passed in 0.17 seconds. It validates source reconciliation, timing/protocol guards, and GPU-window selection. It does not measure task success, latency, or speedup. The current GPU/task denominator is 0/0 because no permitted GPU met the declared clean-GPU and CPU-load gates.

The remaining formal blocker is larger than one code fix: the authoritative checkpoint, coverage, quality/timing aggregation, tolerance, and statistical acceptance contract has not been supplied. Therefore the project can report engineering progress, but it must not claim formal Stage 1 completion.

## How the method works

1. Encode the current observation and instruction.
2. Obtain camera/depth geometry and estimate correspondence with the previous observation.
3. Measure visual difference, camera/robot motion, wrist risk, boundary risk, and cache age.
4. Compute a reuse score.
5. Reuse the KV state only when the score and hard safety checks pass.
6. Otherwise recompute the policy state.
7. Validate the resulting action and record quality, latency, cache behavior, and adverse outcomes.

## Technical view

For a pixel `(u, v)` with depth `z`, camera intrinsics `K`, and camera-to-world transform `T_w←c`, the 3-D point is reconstructed as:

`X_c = z K⁻¹ [u, v, 1]ᵀ`,     `X_w = T_w←c X_c`.

The point is then projected into the new camera frame:

`p′ = π(T_c←w X_w)`.

This gives a geometry-based correspondence test instead of relying only on raw image similarity. A representative reuse score is:

`S_t = w_v Δ_visual + w_m Δ_motion + w_r R_wrist + w_b B_boundary + w_a A_age`.

Reuse is accepted only when the score is below the declared threshold and hard safety checks pass. The latency comparison is:

`T_full = T_encode + T_attention + T_head`.

With reuse ratio `r`, the idealized reused path is:

`T_reuse = T_gate + T_transport + T_validate + (1 − r)T_recompute + T_head`.

The practical objective is not just lower latency. It is safe latency reduction subject to quality preservation:

`minimize average latency` subject to `quality loss ≤ ε`, `unsafe reuse rate ≤ δ`, and the predeclared statistical contract.

## Literature and baseline position

The project builds on several lines of work:

- RT-1 demonstrated a transformer policy for mapping images and instructions to robot actions.
- RT-2 connected vision-language knowledge with robot control.
- LIBERO provided a benchmark for long-horizon language-conditioned manipulation.
- OpenVLA provided an open vision-language-action model and a reproducible research base.
- VLA-Cache studied reuse of internal model computation for faster VLA inference.

GeoReuse is positioned as a safety-oriented extension of cache reuse: it asks not only whether two frames look similar, but whether the relevant physical content remains aligned and whether reuse is safe near control-sensitive regions. The literature links are [RT-1](https://arxiv.org/abs/2212.06817), [RT-2](https://arxiv.org/abs/2307.15818), [LIBERO](https://arxiv.org/abs/2306.03310), [OpenVLA](https://arxiv.org/abs/2406.09246), and [VLA-Cache](https://arxiv.org/abs/2502.02175).

## Novelty claim

The defensible novelty claim is methodological, not “the first cache.” The contribution is the combination of:

- geometry-aware token correspondence;
- explicit wrist and boundary risk;
- a selective reuse/recompute gate;
- fail-closed runtime and source-integrity checks; and
- an evaluation plan that separates engineering evidence from formal certification.

The final paper should claim novelty only after the corrected witness and the predeclared statistical contract are complete.

## What remains to finish Stage 1

1. Pin the observed runtime sources and post-loader generated class structure against exact original APIs.
2. Add and pass the focused regression tests for that narrow representation.
3. Materialize a completely new isolated private copy and audit membership, hashes, regular files, link counts, inodes, and file effects.
4. Run at most one corrected initialization-only GPU witness with zero inference and zero `get_action`.
5. Run matched full inference only if every engineering gate is positive.
6. Apply the authoritative acceptance and statistical contract; if it remains absent, report Stage 1 as NOT CERTIFIED.

## Review-upgraded experiment design

The revised protocol keeps three conditions distinct: full inference, the official VLA-Cache control, and the GeoReuse dynamic wrist-risk condition. Each condition is paired by task and seed on one physical GPU, with fixed source hashes, warm-up, CUDA synchronization, end-to-end `get_action` timing, memory, reuse ratio, adverse outcomes, and exact denominators. The runner fails closed on CPU overload, GPU occupancy, low free memory, UUID changes, source drift, or ownership ambiguity. The CPU validation passed; the GPU matrix remains pending until a clean host is available. The detailed protocol and new validation ledger are in `analysis/review_upgrade_experiment_protocol_20261130.md` and `analysis/review_upgrade_validation_20261130.json`.

## Suggested presentation sentence

“GeoReuse makes VLA inference faster by reusing transformer KV state only when camera geometry, motion, wrist risk, and object-boundary evidence show that the previous state is still safe; otherwise it recomputes. Our preserved comparison is promising, but we report engineering progress separately from formal Stage 1 certification because the final witness and acceptance contract are still pending.”

## Main references

- RT-1: https://arxiv.org/abs/2212.06817
- RT-2: https://arxiv.org/abs/2307.15818
- LIBERO: https://arxiv.org/abs/2306.03310
- OpenVLA: https://arxiv.org/abs/2406.09246
- VLA-Cache: https://arxiv.org/abs/2502.02175

