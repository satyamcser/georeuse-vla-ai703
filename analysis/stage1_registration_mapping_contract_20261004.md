# Diagnostic Registration Mapping Foundation

The new experimental `CameraModelRegistration` composes explicit180degree raw
image rotation, half-pixel resize coordinates and endpoint-aligned TensorFlow
crop coordinates. It supports inverse mapping, patch-center samples, half-open
patch cell bounds and an affine-transformed pinhole matrix in the raw optical
frame. Rotated focal signs are preserved; the result must not be put into an
existing positive-focal CameraIntrinsics object without transforming the frame.

Pinned `libero_utils.py` was read on .81 during this window. Both
`get_libero_image` and `get_libero_wrist_image` use `img[::-1, ::-1]`.
This grounds the image helper rotation; refreshed geometry orientation and
sensor epoch still require validation.

## Verification

23focused tests passed locally0.02s and server1.71s;serverruffpassed.
Tests cover cropareas1.0/0.9/0.5,rotationon/off,square/non-square raw shapes,
inverse coordinates, calibrated raw/model ray equality, sample-centered patch
centers, half-open bounds, cropped-out pixels, signed focal lengths and invalid
configuration/coordinates. Server CUDA was hidden, threadcounts1, offline flags
set, and temporary/cache paths contained in the project. No GPU job was launched.
The preceding registration analyzer/tests also passed their final server lint.

Source SHA at this foundation:
`b8440992d3e2cb151457e5fa9227afab63145552b0a72a79071c02114981babf`.
Immutable original reverified:
`3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

## Remaining Gates

These analytic tests do not execute the loaded preprocessing or establish
simulator calibration/coherence. Next compare against unchanged pinned TensorFlow
crop/resize coordinate references, inspect actual geometry RGB/depth orientation,
and validate source/target frame compatibility from existing captures. Keep JPEG
filtering/content effects separate from the nominal sample-coordinate transform.
Validate loaded image-processor patch ordering and actual tensor shapes before
using this mapping for feature-pair measurements.

The module is experimental and is not connected to production geometry or policy.
Latest production measurement remains+2.39249ms overhead. No feature-error,
neural-safety or speedup claim follows from this foundation.
