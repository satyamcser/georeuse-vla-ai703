# Pose Validation CPU Candidate

3 October 2026, while `private-depth-buffer` GPU validation runs. Active rollout
sources are unchanged. Prototype exists only in the analysis benchmark subclass.

## Candidate

The pinned NumPy 1.26.4 source was inspected read-only. `isclose` uses the finite
formula `abs(a-b) <= atol + rtol*abs(b)`, with default rtol 1e-5. Current SE3
validation explicitly sets atol 1e-5, compares the Gram matrix to a finite identity
matrix, then its determinant to finite scalar 1. The prototype reuses immutable
identity/tolerance arrays and evaluates those same inequalities directly.

Float64 conversion, shape checks, finite input checks, NumPy determinant, accepted
matrix values and error text remain. No validation threshold is loosened and no
validation check is removed. Nonfinite input is rejected before these comparisons.

## Evidence

458 configurations passed locally and remotely: float32/float64 proper rotations,
perturbed rotations, near orthogonality and determinant limits, reflections,
nonfinite rotation/translation entries, malformed shapes, and Python list inputs.
224 were accepted; rejected cases matched exact error messages, accepted cases
matched numeric rotation/translation arrays. Server ruff passed.

| One SE3 construction | Local median us | Server median us |
|---|---:|---:|
| Current NumPy comparisons | 18.436 | 66.914 |
| Isolated finite-reference comparisons | 6.513 | 18.444 |

21 alternating-order blocks, 100 constructions per block after warmup. This is a
component microbenchmark, not capture or full-query latency evidence. Raw samples,
NumPy versions and source hashes are saved in
`stage1_pose_validation_cpu_local_20261003.json` and
`stage1_pose_validation_cpu_server_20261003.json`.

## Next Action

Wait for the active depth-buffer paired profile to exit, report every outcome and
verify its seven source hashes/GPU release. Then consider scoped SE3 integration
with broader package, geometry, adapter and coherence contract tests. Include
extreme finite/overflow and read-only/strided array cases in the extended check.
Record `georeuse/types.py` in provenance if it changes. Keep current tolerances
explicit and immutable; do not silently bind validation to mutable shared arrays.

## Integration and Validation Update

Depth-buffer GPU profile has completed, exit 0, with all seven source hashes
verified before any integration: official and GeoReuse each 24/24 success,
matched overhead +3.52 ms (preceding +4.67 ms). Full mirror/report preserved.
GPU 0 released; timing changes across runs remain descriptive, not isolated causal
estimates. No positive full-query speedup yet.

Extended equivalence checks passed 472 cases, 232 accepted, including extreme
finite values that overflow the Gram product, read-only/strided/Fortran storage,
and finite extreme translations. Matmul warnings suppressed only inside the
diagnostic equivalence probe for both paths; production warning behavior unchanged.

The change is now integrated in `georeuse/types.py`, using private read-only
identity/tolerance arrays, preserving every validation check and exact tolerance.
The benchmark now retains the old NumPy validation as an independent subclass,
so post-integration comparison does not accidentally benchmark new versus new.

Full server CPU suite: **162 tests and 53 subtests passed**, lint, py_compile,
shell syntax and 12-case production dry-run passed. Seven legacy test trace paths
were changed from fixed `/tmp` paths to pytest `tmp_path`; all test output was
contained under project temp/cache directories. Added focused accepted/error/storage
equivalence tests; runner now records `types.py` as eighth runtime source hash.

Integrated server constructor medians: 63.920 -> 17.364 us. Complete paired
two-camera CPU capture (render/refresh excluded): 735.862 -> 580.690 us; full
frame, observation and calibration equivalence checked. Raw artifacts:
`stage1_pose_validation_cpu_extended_local_20261003.json`,
`stage1_pose_validation_cpu_extended_server_20261003.json`,
`stage1_pose_validation_cpu_integrated_local_20261003.json`,
`stage1_pose_validation_cpu_integrated_server_20261003.json`.
The integrated benchmark snapshot was collected before removal of unused prototype
constants; recorded benchmark hash identifies the exact measured version. Runtime
implementation was not changed by that analysis-only cleanup.

New production paired profile launched approximately 14:41 KST on .80 GPU 0:
`stage1-paired-20261003-host80-gpu0-se3-finite-validation`, PID 2339027, expected
15-20 minutes. Fresh seven-host inventory and immediate idle guard passed:
24101 MiB free, 0% utilization, no compute occupants, CPU load 0.29/36 at launch.
Freeze runtime, then mirror/report all outcomes, verify eight source hashes and
own runner/GPU release before further changes.
