# Pinned TensorFlow Registration Reference

CPU reference audit complete4October2026around04:03KST. Raw evidence:
`analysis/stage1_registration_tensorflow_reference_20261004.json`.
Analyzer: `analysis/stage1_registration_tensorflow_reference.py`.

## Measured Agreement

Unchanged pinned camera helpers and the extracted unchanged `crop_and_resize`
were executed with TensorFlow2.15.0 and CUDA hidden. The camera helpers perform
exact180degree rotation on both primary and wrist coordinate fields.

| Reference | Cases | Maximum absolute coordinate discrepancy |
|---|---:|---:|
| Pinned TF crop versus registration inverse, policy224float coordinates | 3cropareas | 0.0000301163px |
| Pinned rotation + TF Lanczos3 resize + pinned crop, patch averages versus nominal inverse | 18camera/shape/crop combinations | 0.002492898px |

Shapes were224x224,256x256 and320x240;cropareas1.0,0.9and0.5.
The pipeline comparison omits JPEG and uint8 rounding deliberately so image
content artifacts do not substitute for ray geometry. The prior end-to-end
JPEG/uint8 ramp evidence remains separately preserved.

25focused server tests passed7.11s andruffpassed. Compilation passed locally.
Server threads were limited to1,offline flags set andalltemporary/cache/output
paths contained in the project. No GPU allocation or model/simulator run occurred.
Camera/policy helpers, actual TF implementation files, analyzer and registration
source hashes are recorded inJSON. Mirrored camera/policy andlocal analyzer/
registration hashes allmatchthe audit; no postmeasurement source modification.

## Missing Physical Evidence

The saved2111 features, slot records and correspondences do not contain the
raw geometry RGB/depth/calibration frame arrays needed to prove equality with
themodel-input observations. Existing matchingaction/inputRGB hashes between
2036and2111 establish repeatability, not model-versus-refreshedgeometry coherence.
Geometry calls force_update=True; this cannot be removed or treated as identical
to an earlier step observation without direct evidence.

Next inspect actual robosuite calibration/render image-axis conventions and
compare model-input and refreshed geometry source epochs/arrays. If existing
evidence cannot support that comparison, a separately tested opt-in observation
trace should capture both sources while preserving current actions and mandatory
fresh geometry. This is a distinct missing-contract diagnostic, not a repeat of
the previous capture for more samples.

The registration module remains experimental. It does not prove physical camera
calibration, depth/pose coherence, loadedprocessor pixel identity, neural state
error, action safety or speedup. Latest production overhead remains+2.39249ms.
