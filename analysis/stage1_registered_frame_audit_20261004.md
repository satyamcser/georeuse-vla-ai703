# Calibrated Model Coordinate And Saved Frame Audit

Completed CPU-only on4October2026 around15:12KST during the renewed window.
No model forward, renderer launch, sensor refresh or rollout was added.

## Coordinate Composition

New isolated diagnostic module
`georeuse/experiments/calibrated_model_registration.py` composes the tested
model-from-raw integer-center crop/rotation map A with the measured
CV-from-raw corner-coordinate bridge B. Model calibration is
`A @ inverse(B) @ K_cv`. OpenGL raw coordinates use
`B(c,r)=(c+0.5,H-r-0.5)`; the pinned OpenCV sensor row reversal gives
`B(c,r)=(c+0.5,r+0.5)`. Signed axes remain in the original CV optical frame.
The module reuses existing positive-focal backprojection, rigid transforms and
projection results. Production geometry does not import or use it.

Final34focused remote tests passed0.62s with CUDA hidden, threads1, offline,
temporary/bytecode/pytest files contained in the project. Tests cover conventions,
rotation/crop, both camera shapes, inverse rays/world roundtrips, crop bounds,
behind-camera exclusion, input preservation, invalid calibration/depth, source
pins and retaining unknown metric origins. Ruff/format passed. Initial synthetic
ray tests exposed an absolute-zero comparison at1e-16 roundoff; a1e-12 absolute
tolerance corrected that test. Its failed XML and preliminary/final passing XMLs
remain preserved. The previous full suite393tests+67subtests is historical;
this change was checked with its34focused contracts, not a new full-suite claim.

The composed mapping also reproduced all four saved1453renderer plane cases,
62,716samples and their world-plane residuals within1e-12m. This reused captured
arrays; it did not rerender the scene.

## Existing0555Frame Evidence

The analyzer verifies all10private NPZ file hashes and array fingerprints,
query bindings, witnessed raw RGB/normalized-depth origins, camera identities,
source/fresh sample states, and the pinned calibration source. Saved field-of-view
values reconstruct fresh intrinsics exactly20/20; witnessed fresh RGB poses
reconstruct saved CV calibration poses exactly20/20. Original source poses come
from the same0555sensor invocation records, without assigning them to another run.

Source axial depth is newly derived offline from witnessed normalized samples
and sample-time clipping coefficients in the pinned arithmetic order. This
derivation does not assign provenance to historical runtime metric arrays.
For each selected raw sample in the model crop, its source world point is
projected into the fresh camera while assuming that world point stays fixed.

| Evidence | Primary | Wrist |
|---|---:|---:|
| Camera/query samples |10|10|
| Raw samples examined |655,360|655,360|
| Source samples inside model crop |585,640|585,640|
| Projected samples inside target crop |585,640|572,023|
| Excluded target samples |0|13,617|
| Sample-weighted mean camera reprojection shift (model px) |1.808e-14|1.629149|
| Maximum camera reprojection shift (model px) |1.030e-13|14.917092|
| Witnessed fresh metric-depth origins |0/10|0/10|

The wrist maximum exceeds a14-pixel model patch width. These are camera-motion
projection estimates under a static-world assumption, not observed optical flow,
validated surface correspondence, visibility or a neural error measurement.
Each per-query p95 and denominator is retained in the validated JSON. The fixed
primary camera has essentially zero camera-induced shift despite previously
measured raw/fresh RGB differences; camera motion alone does not explain those
differences. No claim that lag explains every difference or that projected
points are visible/static is supported.

## Remaining Gates

All20fresh metric arrays retain their historical unknown lineage. Both
`registered_feature_errors_supported` and
`physical_task_registration_validated` remainfalse. The tested ray convention
does not turn crop membership into an occlusion test, and an analytic pixel
sample location does not describe the complete JPEG/filter/vision receptive field.
Existing2111feature hashes remain useful for determinism only; this audit does
not attach0555poses to those older tensors.

The specific missing evidence is joint, same-process query binding of original
model RGB/depth sample origins, witnessed existing normalized-to-metric geometry
conversion, and actual already-computed vision/projector tensors. Existing
`--sensor-origin-trace`, `--frame-coherence-trace`, `--cache-slot-trace` and
`--vision-boundary-trace` provide individual components. Next test their combined
wrapper/callback ordering, query identities, reset/failure paths and output
equivalence on CPU. A distinct short combined observation trace is justified
only after those contracts and fresh seven-host/GPU guards pass. Its purpose is
to close this missing joint contract, not to add repeated evaluation samples.
It must retain mandatory fresh geometry and default-disabled production behavior.

No expanded-pool intervention or paired quality/latency rerun is currently
supported. Latest measured production remains+2.39249ms overhead.

## Provenance

- Mapping SHA256 `f28b91b003c8f3c553506c23d18d804e7ed270f899c1559f4ca361723f9c6ed3`.
- Analyzer SHA256 `b09654490ded8f5baa30017274f8438ad65818e0e723e730272c837658a57f18`.
- Validated JSON SHA256 `ae5745d7995cd2dc210a3559dd06f6e2b4669b7cafc2df0eec9ad543804c3738`.
- Preliminary `analysis/stage1_registered_frame_audit_20261004.json` preserved.
- Final `analysis/stage1_registered_frame_audit_validated_20261004.json`.
- Final XML `analysis/stage1_registered_frame_cpu_final_20261004.xml`.

Local/server mapping/analyzer/report hashes match. Original immutable spec hash
is unchanged. All completed CPU commands exited; no own GPU/test/session active.
