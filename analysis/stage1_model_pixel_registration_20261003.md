# Model Pixel Registration CPU Audit

This closes the report for the CPU audit from the preceding provenance window.
Raw evidence: `analysis/stage1_model_pixel_registration_cpu_20261003.json`.
Analyzer: `analysis/stage1_model_pixel_registration_audit.py`.
Source snapshots: `artifacts/remote/processor_registration_sources_20261003`.

## Findings

The inspected checkpoint uses two224x224 fused vision streams, resize-naive,
bicubic resize and224x224 center-crop in the image processor. At the prepared
224x224 input, these processor spatial operations preserve the input extent.
Model source checks establish primary patches0-255, wrist256-511; the two
featurizers concatenate features along the hidden dimension for each patch.

Before the processor, the pinned policy helper performs JPEG encode/decode,
Lanczos3 resize and a0.9area center crop. A256x256 uint8 coordinate ramp passed
through the unchanged extracted helpers yielded:

| Comparison in raw256coordinate domain | Mean L2 pixels | Maximum L2 pixels |
|---|---:|---:|
| Prepared patch samples versus current continuous full-grid centers | 5.107526 | 10.287154 |
| Prepared patch samples versus full-grid sample centers | 4.961478 | 9.582564 |

These are image-content measurements including JPEG, filtering, rounding and
uint8 conversion. They do not define a calibrated camera-ray transform.
The historical180degree rotation was compared separately; its deliberately
different coordinate convention must not be combined with the crop-gap statistic.
The earlier isolated floating-point crop audit measured up to5.3883px shift in
the224input domain; that measurement has a different domain and preprocessing
scope from this end-to-end uint8 ramp.

## Validation and Limits

Two focused server tests passed with CUDA hidden, threads1, contained pytest
temporary paths and offline environment. Local py_compile passed; local pytest
could not import NumPy from the system Python. A server ruff import-order fix
was applied after the test run; final server lint passed in the renewed window.
The saved JSON records the measured analyzer
hash; later formatting does not change or retroactively replace that snapshot.

The audit uses extracted pinned policy helpers and textual processor/model source
checks; it does not execute the full loaded processor or establish simulator
RGB/depth/pose alignment. Camera flips, exact sample-coordinate conventions,
intrinsics and inverse mapping require independent validation. No production
geometry, historical baseline, tensor or policy was changed by this audit.

The next authorized window develops explicit diagnostic registration and validates
actual frame compatibility before interpreting geometry-indexed feature errors.
