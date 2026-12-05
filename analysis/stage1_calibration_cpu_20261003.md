# Camera Calibration CPU Diagnosis

3 October 2026, autonomous three-hour window. Active paired GPU sources were
left unchanged. No simulator environment, renderer, model or CUDA context was
created by this diagnostic; pinned robosuite helpers were imported with CUDA
devices hidden and project-contained caches. Import emitted EGL device-access
warnings and the existing Gym maintenance warning; benchmark completed normally.

## Evidence

`_capture_calibrated_frames` creates full calibration metadata, but the runtime
tracer consumes only the frame constructed from intrinsics and world-frame pose.
The pinned `get_camera_transform_matrix` repeats intrinsic/extrinsic extraction
before multiplying expanded intrinsics by `pose_inv(pose)`.

Isolated candidates in `stage1_calibration_cpu_benchmark.py` compared:

| Two-camera calibration | Median CPU time |
|---|---:|
| Current complete metadata | 53.336 us |
| Recompose projection from already-extracted matrices | 37.260 us |
| Only runtime-required intrinsics and pose | 21.474 us |

Alternating order over 21 blocks, 100 calls per block, after warmup. Both candidates
matched their expected fields exactly across 36 synthetic configurations: four
rotations, three fields of view and three image dimensions, each with both cameras.
The recomposed candidate matched the entire calibration dictionary; the reduced
candidate intentionally omitted `world_to_pixel`, matching retained fields only.
Raw samples and four source hashes are saved in
`stage1_calibration_cpu_server_20261003.json`. Server ruff passed.

## Decision

Do not prioritize a runtime calibration change now. These synthetic component
savings are only approximately 0.016 or 0.032 ms, versus the preceding measured
production overhead of +6.49 ms. They do not establish rollout savings. Preserve
default calibration artifacts and forced fresh observations. Keep attention on
geometry joining, correspondence and repeated target-filter/KV-staging passes.

The target-filter and KV-staging methods separately scan the same cached plan,
construct attention sets and rotate target indices. A single-pass alternative is
a candidate for an isolated equivalence/cost probe after the running scalar-finite
profile finishes; preserve output sorting, move ordering, collision decisions and
risk-policy fallback. No such runtime change has been made yet.
