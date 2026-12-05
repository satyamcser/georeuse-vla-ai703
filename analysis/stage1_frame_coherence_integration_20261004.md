# Frame Coherence Diagnostic Integration

Completed 4 October 2026, 04:47 KST. CPU integration only; no new simulator,
model inference or GPU job was run.

## Contracts

Explicit `--frame-coherence-trace` is disabled by default. It currently requires
official VLA-Cache, cache-epoch temporal control and existing geometry capture.
Disabled integration returns before importing the recorder or inspecting objects.
The recorder installs after the temporal/slot wrappers, so its query scope encloses
the existing geometry capture. It closes before the inner slot controller.

`SameFrameGeometryTracer._capture_current_frames` invokes an optional observer
with its already-captured mapping, environment and geometry query number. It does
not refresh sensors a second time, change returned frame objects or alter policy.
The recorder now accepts the actual all-camera calibration mapping produced by
`_capture_calibrated_frames`, not just isolated per-camera test dictionaries.

Passive facts read the actual loaded IMAGE_CONVENTION, camera sensor function
source hashes, calibration helper hashes, logging/macros source hashes and current
simulation time/qpos/qvel. Missing facts are explicitly unknown. No sensor or
simulator method is called to collect these facts. RGB/source association does
not prove calibrated ray registration; that field remains false.

Summary and timing manifests label this trace. The paired production report
rejects frame-coherence-instrumented timing rather than mixing it with trace-off
latency results.

## Import Logging Containment

Read-only inspection confirmed the pinned robosuite `utils/log_utils.py` creates
`logging.FileHandler("/tmp/robosuite.log")` when file logging is enabled. For this
diagnostic only, both profiler and evaluator upstream imports use a scoped
FileHandler constructor wrapper: redirect this exact legacy destination to
`<local_log_dir>/robosuite-import.log`, refuse other external file log destinations,
and restore the constructor on success or exception. Pre/post checks reject an
already-loaded robosuite logger outside the diagnostic run directory. No installed
library source, legacy external log or other process is modified. Default imports
are unchanged. Logging containment is CPU-tested, not yet exercised by an actual
robosuite import in a new diagnostic process.

## Validation

- Focused recorder/integration/geometry/production-report tests: 40 passed and
  5 subtests, 0.90 seconds.
- Final full server CPU suite: 329 passed and 67 subtests, 12.78 seconds.
- Changed-file server ruff and local py_compile passed.
- CUDA hidden, one thread, offline, all server temporary/cache paths contained
  under the authorized project. No active test/session remains.
- Immutable original SHA-256 unchanged:
  `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

Final recorder SHA: `3e65a7c5c6bfe2a43fb0dd0d1b889943a732973322136463aaaa37fd7087132f`.
Logging helper SHA: `0efd5aa03a4c65677752d6f5a274b7a06883c4820df2db3f174b78e19221abee`.
Integration tests SHA: `5a588de607d6bd548a22ba1c5dc2e56fe42ff083fe9691b86b556130429a0663`.
Logging tests SHA: `2077c2d6a5f315597639809097483f83fa996442c900d7eb09c0c1c1c1138b44`.

## Next Gate

Prepare a unique guarded coherence diagnostic launcher with complete source pins;
include passive depth-conversion scalars and actual camera pose facts if required
for normalized-versus-metric depth comparison. Before any GPU launch obtain a
fresh seven-host inventory and immediate occupancy guards. A short official
cache-epoch task0/seed7 trace would capture distinct missing raw model-versus-fresh
geometry evidence, not repeat prior feature captures for additional samples.
Freeze runtime until exit; mirror and verify provenance, own process exit and GPU
release before further edits. Do not interpret geometry-indexed neural errors
before real frame/calibration contracts pass. Latest production remains
+2.39249 ms overhead, not speedup.
