# Sensor-Origin Observer CPU Foundation

Completed 4 October 2026, 05:37 KST. No GPU, real simulator, renderer or model
was run for this foundation. Production evaluator behavior is unchanged.

## Implemented Contract

`georeuse/experiments/sensor_origin_observer.py` installs instance-scoped
Observable update/reset hooks only when explicitly enabled. Installation pins
the actual update, reset, camera sensor and transform source files; verifies
camera closure names, depth-cache names and the RGB/depth pairing; records
sampling interval, enable/active flags, shape and default-transform settings.
The disabled installer returns before inspecting its arguments.

The temporary sensor wrapper calls the original sensor exactly once and returns
its original object. A supplied passive state reader snapshots before and after
that successful call; it must not invoke simulation, sampling or RNG operations.
There is no extra sensor/update/forward/step/filter/delayer invocation. Hooks
restore the sensor in a finally block and do not overwrite a later hook owner.

Known post-update arrays require strong object identity and a private byte
fingerprint. Unsampled updates retain the original sample record. RGB sampling
binds the shared depth buffer to that render's record; later depth reads do not
acquire their own read-time render origin. The pinned Observable update itself
copies depth into the cache, so the observer verifies and records that internal
copy's lineage. External equal-byte copies and views are not accepted as proof.

Reset, replacement, mutated buffers, non-default transforms, unsupported sensor
functions, ambiguous sampling, metadata errors and partial failed updates mark
the affected lineage unknown. Failure does not imply array or timer rollback.
Each origin explicitly leaves physical registration unvalidated. Source pins
are checks of this loaded CPU contract, not retroactive evidence for older runs.

## Verification

The tests execute the unchanged pinned Observable and camera sensor AST with
the existing tagged CPU clock, without importing robosuite initializers.

- 22 focused cases passed in 0.68 seconds before final metadata pin refinement;
  all 22 also passed in the final full regression.
- Final full contained server CPU suite: 362 tests and 67 subtests passed in
  12.77 seconds; Ruff passed. CUDA hidden, thread counts one, offline, project
  TMPDIR/cache paths and unique pytest basetemp were used.
- Tests cover sample/unsampled/force behavior, both cameras, shared depth read
  at a later clock, cache copy rejection, resets/replacements, changed sensor
  functions, transforms/delays, failed updates/resets, ownership/restoration,
  private metadata, output object identity, values, timers, render counters and
  default/non-default RNG equivalence.
- Initial failures were fixture issues (missing model timestep, missing sensor
  modality) and a depth-lineage omission for the pinned update's internal copy.
  These were corrected before final measurements; no production fix was made.

Final raw evidence is `analysis/stage1_sensor_origin_full_cpu_final_20261004.xml`.
The preceding full-suite XML is preserved separately; no artifact was removed.

| Artifact | SHA-256 |
|---|---|
| Observer | `96ba2a1761a2f54a223243c2d678b08f62ed4106f279a2b077473e82ffc6c509` |
| Tests | `c0f9f28af09554d59e67ae3939de0caf6d67606538854d59acf745dcab003a27` |
| Final regression XML | `faba2e8fee03131d79534aec1b906316f2abb63d2d881778d3dac8b96053d7a7` |
| Pinned Observable source | `439a08b80ae70ecf683206167c341d81704b6abf8a41cae5a30137bc2eb4951c` |
| Pinned camera sensor source | `47bc637ca19b044674075b14c32b3e1cdc827703c74bcec865127e2b51d14972` |

Immutable original specification SHA remains
`3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

## Remaining Gates

The module is not connected to the evaluator. Real sampling timestamps, original
camera poses, frame/calibration compatibility and numerical boundary errors
remain unmeasured. Tagged samples and ages do not establish neural safety,
quality, FLOPs or speedup. Latest production remains +2.39249 ms overhead.

Next integration must install before existing episode/reset/step sampling,
resolve the actual underlying environment and registry, reject registry identity
replacement or unobserved hard-reset sensor reconstruction, and close hooks on
all exit paths. Its state reader must passively snapshot actual sample-time
camera poses/state. Bind preparation's raw arrays to the current observable
objects before private copying; copies alone cannot date a frame. Capture fresh
geometry origins through the existing refresh callback, not another refresh.

Test default no-op, reset/install ordering, query-camera identity, depth lineage,
scope failure and timing exclusion before any distinct missing-origin diagnostic.
That launch requires a fresh seven-host inventory and all existing occupancy,
source-pin, unique-root, containment and deadline guards. Independently validate
the OpenGL-to-CV calibrated ray/pixel-center bridge before geometry-indexed
neural errors. Do not repeat completed captures for extra samples or repair the
historical baseline silently.
