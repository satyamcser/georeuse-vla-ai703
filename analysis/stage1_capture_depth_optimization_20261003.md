# Capture CPU Diagnosis and Private Depth Buffer

3 October 2026. The preceding production paired profile completed with matched
GeoReuse overhead +4.67 ms, official/GeoReuse each 24/24 success. This document
records CPU component evidence for the next scoped change, not a new rollout result.

## Diagnosis

Synthetic sensors with pinned robosuite helpers, 256x256 RGB-D, no renderer or
simulator environment. Refresh/render cost is excluded. Pre-change CPU medians:
two-camera capture preparation 835.195 us, one-camera correspondence 253.641 us,
one-camera correspondence summary 85.393 us. cProfile identifies depth conversion
and validated SE3 construction as important capture costs. Its nested cumulative
buckets overlap and must not be summed or treated as uninstrumented timings.

Raw diagnosis: `stage1_capture_correspondence_cpu_server_20261003.json`.
Import emitted existing EGL/Gym warnings, but CPU probes completed normally.

## Scoped Change

`_metric_depth_from_normalized` in `georeuse/experiments/libero_correspondence.py`
uses the pinned formula `near / (1 - depth * (1 - near / far))`, with identical
float64 arithmetic, bounds assertions and operation order. NumPy operations write
only to one private copied buffer, reducing temporary arrays. Borrowed normalized
sensor arrays remain unchanged, including read-only and strided inputs. Camera
refresh, calibration, metric depth validation, geometry and wrist-risk logic remain.

The runner now records this file as a seventh runtime source hash.

## CPU Verification

- 54 configurations matched the actual pinned helper exactly: three shapes, two
  dtypes, three storage layouts and three near/far/extent combinations. Five invalid
  depth cases retained rejection. Source hashes recorded.
- 70 focused server tests passed across correspondence, adapter, smoke, projection,
  geometry join and rollout tracer; ruff, py_compile and runner syntax/dry-run passed.
- Integrated 256x256 float32 conversion median per camera: 155.716 -> 108.403 us.
  At 128x128 float64, 30.891 -> 32.493 us was slightly slower; preserve this result.
- Paired whole two-camera capture preparation matched complete observations,
  calibration metadata, frame arrays, intrinsics, poses, metadata and timestamps.
  Median 836.786 -> 732.914 us, alternating order over 21 blocks, 100 calls each.
  This approximately 0.104 ms component saving excludes sensor refresh/render.

Artifacts: `stage1_depth_conversion_cpu_server_20261003.json` (pre-integration),
`stage1_depth_conversion_cpu_runtime_server_20261003.json` and
`stage1_capture_correspondence_cpu_private_buffer_server_20261003.json`.

## Active Validation

Production paired inference, tasks 0/1/2/9, seeds 7/11/13, ABBA/BAAB ordering,
48 episodes total, official versus GeoReuse on the same physical GPU:
`stage1-paired-20261003-host80-gpu0-private-depth-buffer`.

Launched at approximately 14:21 KST on .80 GPU 0, runner PID 2314657, expected
15-20 minutes. Seven permitted hosts inventoried first; selected GPU had 24101 MiB
free, 0% utilization and no compute occupant; host CPU load 0.88/36 at launch.
Immediate idle guard passed. .66 was not accessed; .82 reset SSH; Michael's .62
processes were left untouched. No training or other-user process changes.

Freeze runtime sources until exit. Preserve every result, mirror/report, verify all
seven hashes, own runner exit and GPU release. No full-query latency gain claimed
until this validation completes; small component savings may be below rollout noise.

## Completed Paired Validation

Verified at approximately 14:37 KST: exit 0, all 12 planned cases / 48 episodes and
query identities validated. Official 24/24 and GeoReuse 24/24 success. Warmed full
query means 210.86 / 214.38 ms; matched episode overhead **+3.52 ms**, compared with
preceding +4.67 ms. This sequential difference is not an isolated causal estimate
of the smaller CPU-buffer saving. Deterministic repeats are not independent quality
trials, and positive end-to-end speedup remains outstanding.

All seven source hashes verified before subsequent pose-validation edits; own
runner exited and GPU 0 released (35 MiB used, 24101 MiB free, 0%, no compute
occupants). Full local mirror under `artifacts/remote/` with the same run name;
report `analysis/stage1-paired-20261003-host80-gpu0-private-depth-buffer_report.md/json`.
