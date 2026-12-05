# Camera Axis Source Contract

The installed robosuite package resolves to the project-pinned archive
`robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df`.
CPU source audit: `analysis/stage1_camera_axis_contract_20261004.json`.
Exact source snapshots: `artifacts/remote/robosuite_axis_sources_20261004`.

## Conditional Finding

Pinned macros default to IMAGE_CONVENTION="opengl". The renderer sensor applies
row step1foropengl and-1foropencv to both RGB anddepth. The calibration helper
corrects MuJoCo camera axes bydiag(1,-1,-1) to OpenCV optical axes, using positive
focals andprincipalpoint(width/2,height/2).

GeoReuse's calibrated capture passes observation RGB/depth to its adapter without
row reversal; the adapter also retains those arrays. Therefore, if the running
sensor uses the opengl convention, directly indexing those arrays with OpenCV
calibrated pixel rows lacks a vertical bridge. In integer sample coordinates
that bridge israw_y=height-1-calibrated_y. It is separate from the pinned model
helpers'180degree image rotation, resize andcrop. A reflected image matrix has
signed axes; changing camera poses or forcing positive focal signs is not a
substitute for an explicit coordinate convention.

This is a conditional source-contract finding. No historical runtime macro,
actual renderer image/landmark or quality/latency effect has been measured here.
The scoped source search found a LIBERO import of macros, but this does not prove
the effective sensor setting in a constructed environment.

## Validation

Unchanged isolated AST methods were executed using synthetic renderer buffers,
an identity sensor decorator and mathematical make_pose/inverse stubs. Eight
sensorcases cover two cameras, two resolutions andbothimageconventions. All
RGB/depth row transformations match exactly andsynthetic buffers remain unchanged.
Two calibration cases roundtrip pinhole projection within1e-10pixels andretain
the documented optical-axis correction. Two focused CPU tests passed0.73s;
ruff/compilationpassed. CUDAhidden,threads1,offline andcontainedtemporarypaths.

No robosuite package initializer or simulator was imported: its source config
enables a defaultexternal/tmp log, which would violate project-write containment.
The first synthetic audit invocation failed because depth=True shadowed its
renderer stub's depth argument; that harness bug was fixed before producing
the measured JSON. It yielded no experiment artifact or policy change.
All four mirrored source hashes andthe analyzer matchthe auditJSON.

## Next Observation Contract

Add explicit opt-in observation capture before any physical/neural conclusion:
record actualruntime image convention, sensor functions andloaded source hashes,
model-query rawcamera inputs, preparedpolicy inputs, mandatoryrefreshedgeometry
RGB/depth/calibration andquery epochs. Capture private arrays from existing
operations; do not addanotherrefresh or alter thegeometry/action/caching flow.
Use no-op defaults andtests for buffer mutation, query resets, failures,
install/uninstall andbothcamera mappings. Instrumented timings remain excluded.

Potential hooks: process-local get_libero_image/get_libero_wrist_image wrappers
for model-source raw arrays; a callback from the existing calibrated geometry
capture for refreshedarrays; query scope aroundget_action to bind both to actual
modelquery/cache epoch. Keep failed/missing/stale associations unknown.
Any new small realdiagnostic must pass thoseCPUcontracts, fresh sevenhostinventory
andoccupancyguards andpreserve historicalbaselines/sourcepins.

Productioncalibration andgeometry remainunchanged. Latestproduction measurement
stillhas+2.39249ms overhead; no speedup or neural-safety claim follows.
