# Typed Metric-Depth Lineage CPU Gate

Completed 4 October 2026, approximately 06:19 KST. No GPU, model, actual
renderer or new episode ran. This closes a CPU integration contract, not the
remaining physical camera-ray registration gate.

## Contract

`metric_depth_lineage.py` retains a strong reference and fingerprint only for
a private float64 metric-depth output witnessed at the existing conversion
point. The original normalized HxWx1 array must still have a known sensor
origin. Shape, storage independence, finite values, clipping coefficients and
the exact pinned operation order are independently checked. The witness keeps
the original RGB-render sampling sequence, environment/reset epoch, input/output
fingerprints, conversion source pin and near/far/extent coefficients. It never
labels the conversion time as a new sensor sampling time.

The optional callback in `_capture_calibrated_frames` receives the original
normalized array and the already-computed metric output before the mapping
entry is replaced. The existing mandatory refresh remains exactly once.
`SameFrameGeometryTracer` forwards the callback only when explicitly installed;
the evaluator connects it only alongside the opt-in sensor/coherence trace.
With instrumentation disabled, no callback or new diagnostic import is used.
Policy tensors, actions, depth values and fresh-geometry selection are unchanged.

Copies, views, mutated outputs, unsupported shapes/dtypes, storage aliases,
unknown input origins, different cameras/environments/reset epochs and failed
conversion validation remain unknown. Reset/release clears the bindings.
Changing the borrowed input after successful conversion does not change the
private output's original sampling provenance. Only the latest witnessed output
per camera is retained. This is not a calibrated ray or neural-safety witness.

## Verification

- 59 focused server CPU tests passed in0.95s: typed witness contracts, actual
  pinned Observable/camera-sensor AST with a fake renderer, existing capture,
  sensor lifecycle and disabled frame-coherence integration.
- Full server CPU suite:393tests+67subtests passed14.67s. CUDA hidden, threads1,
  offline, unique project-contained pytest temp/cache/report paths.
- Changed-source Ruff, local compilation and launcher shell syntax passed.
- Actual capture test observes exactly two original camera renders, binds metric
  outputs to the RGB sampling sequence, rejects equal-byte copies and clears
  provenance on reset. This is fake-renderer evidence, not a real episode.
- Source, test and XML hashes matched local/server. Immutable original SHA
  remains3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6.

Evidence: `stage1_metric_depth_lineage_focused_cpu_20261004.xml` and
`stage1_metric_depth_lineage_full_cpu_20261004.xml`.

| Artifact | SHA-256 |
|---|---|
| metric_depth_lineage.py |1752b44f7a02f40d84d1c758c993f3937ce89a74b1632a407223964141c8a0af|
| sensor_origin_trace.py |9326e5f53c558a38fec2d4f6a9b77142a9e5d8b555781d12a9b82ecc116e10e0|
| Full CPU XML |3b84616fc8f9f18c4fbced7914e626ec8c86231c32a5f3c74d77acfd58fca7d1|

## Preserved Gate

Historical0555trace still has zero verified joint metric-depth origin pairs.
Neither its arrays nor its preliminary/validated reports were rewritten.
No retroactive lineage or source-pose proof is assigned to2111feature tensors.
A future distinct diagnostic can exercise the conversion witness when needed;
do not rerun the model merely to fill this counter.

Next: actual renderer/OpenGL-to-CV pixel-center and landmark/depth-plane
calibration contracts, with isolated CPU checks before any tiny renderer probe.
Fresh seven-host inventory/occupancy/source/log-containment gates are mandatory
before a GPU launch. Geometry-indexed feature errors remain gated. Latest
production+2.39249ms is overhead, not speedup. No own active job remains.
