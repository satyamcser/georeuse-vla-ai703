# Cached Observation Sampling Contract

Completed 4 October 2026, 05:19 KST. CPU source execution and saved-frame analysis
only; no new GPU job, renderer initialization, model inference or policy change.

## Exact Source Execution

The pinned archive's unchanged `Observable` class, defaults and sensor decorator
were extracted with AST, together with `MujocoEnv.step`, `_get_observations`,
`_update_observables` and `RobotEnv._create_camera_sensors`. Package imports and
initializers were not executed. A deterministic tagged clock/render/controller
stub supplies samples, not physical MuJoCo dynamics or image/depth values.

Pinned behavior:

- Ordinary `_get_observations(force_update=False)` returns current observable
  values without invoking an update or resampling camera sensors.
- `step` forwards/steps the simulator and updates observables at model substeps,
  then returns these cached observations at the control-step boundary.
- Camera sampling rate is configured as `self.control_freq`. The observable
  scheduling condition samples once near the beginning of a sampling period;
  later substeps can return that earlier value.
- `_get_observations(force_update=True)` calls each observable's update with the
  model timestep. Forced update increments its sampling timer and resamples even
  without an intervening simulation step. It may change subsequent sample phase.
  Existing GeoReuse fresh capture already has this behavior; this audit adds no
  refresh and does not replace or alter it.
- Camera RGB sensor stores its rendered depth in the shared observation cache;
  the separate depth sensor reads that cached depth rather than rendering again.
  A depth sensor invocation time therefore is not automatically a depth render time.

Nine synthetic configurations cover10/20/40Hz and no forced refresh, refresh every
control step, or every eighth control step. All108forced events resample both
cameras exactly once, preserve the fake simulation clock and maintain paired
RGB/depth tags. At20Hz with source-default2ms model substeps, ordinary observations
without forced updates lag the fake clock by48ms. In one eighth-step example:
clock0.400s, ordinary tag0.352s, forced tag0.400s; timer increases approximately
0.002s without a clock step. These are synthetic scheduling results, **not the
measured age of any0455model image**. The40Hz configuration also exposes integer
substep truncation of a25ms control period into twelve2ms fake simulation steps;
it is an explicit stress case, not the actual LIBERO runtime configuration.

## Saved0455 Evidence

Reverified private array/file hashes and compared original raw robot observation
values against fresh geometry observation values. Counts below are ten unique
queries, not twenty duplicated camera copies of the same robot observation.

| Saved observation quantity | Different queries | Maximum absolute component difference |
|---|---:|---:|
| End-effector position | 10/10 | 0.003863294565m |
| End-effector quaternion | 10/10 | 0.001867054894 |
| Gripper joint position | 10/10 | 0.001379056888 |

Quaternion component difference is not an angle. No physical camera or sensor
timestamp is inferred from these values. They strengthen the finding that the
raw observation and the refreshed observation contain different measurements,
despite identical passive current simulation state at preparation and capture.

All20/20 saved fresh camera calibration matrices exactly equal the current
passively recorded simulator camera position/rotation with the pinned OpenCV
axis correction `diag(1,-1,-1)`. Maximum matrix component residual0.0. This verifies
fresh calibration against current recorded camera data, **not calibration of the
older model-source sensor frame**, and does not validate the framebuffer-to-ray
pixel-center convention by a physical landmark.

## Renderer Inspection

Pinned `MjSim.render` dispatches to the offscreen render context and reads pixels;
`MjRenderContext.render` invokes `mjv_updateScene` and `mjr_render`;
`read_pixels` returns `mjr_readPixels` buffers without an explicit array row flip.
No renderer call was executed in this audit. OpenGL row order and the previously
confirmed CV calibration convention still need a separately grounded physical
ray/pixel bridge. RGB row-flip difference between two raw arrays is not that test.

## Validation And Pins

Five focused server CPU tests passed0.67seconds; ruff passed. CUDA hidden, one
thread, offline and project-contained temporary/cache paths. Latest full suite
remains335tests+67subtests from the preceding integration; it was not needlessly
rerun for this independent CPU analysis. No production runtime source was edited.

Raw: `analysis/stage1_observation_sampling_contract_20261004.json`.
Analyzer SHA: `8b845e9a0bf26237f7a1e6a98430e117571ad6d69aa50b9bd78841423665a801`.
Test SHA: `cb362f2da083c46ed9bc69c803062ae0bbbfe0a60ecf260980c7658f1749deb9`.
Five source snapshots under `artifacts/remote/observation_sampling_sources_20261004`:
base SHA16a044bf28cd39623c286d72f8be2f3789d53e215d77bef3b88ca33511c87687;
observable SHA439a08b80ae70ecf683206167c341d81704b6abf8a41cae5a30137bc2eb4951c;
renderer SHAf282a5a48dd215363ce3f981ce4126d91639c6e00fa530f0615cd5ab598372a8.
Sensor/macros hashes match the earlier actual loaded0455pins. These additional
base/observable/renderer hashes do not retroactively prove0455method dispatch,
overrides, timer phase, filter or delay configuration.

## Next Gate

Implement and CPU-test separate opt-in sensor-origin metadata, not a sampling
policy change. Observe original successful sensor calls and associate returned
observable objects with their original sample state/pose. Keep strong references,
fingerprints and explicit unknowns; do not stamp every update or depth sensor call
as a new render. Preserve origin through shared RGB-depth cache values, ordinary
unsampled updates, resets, returned views/copies and failed calls. Capture actual
loaded method/class/filter/delayer pins and settings without calling them again.
No additional sensor calls, observable updates, simulator forward/step, config,
RNG or counter writes. Default remains disabled. Test output/identity/RNG/counter
noninterference and ownership/restoration before any distinct missing-contract
capture. Existing0455raw/saved evidence comes first; no repeated rollouts simply
for samples. Registration and geometry-indexed neural-error gate remains blocked
until source sample pose and physical ray conventions are validated. No speedup
claim; latest production remains+2.39249ms overhead.
