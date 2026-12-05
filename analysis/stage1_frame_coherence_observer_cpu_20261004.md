# Observation Coherence Recorder CPU Foundation

New separate experimental module:
`georeuse/experiments/frame_coherence_capture.py`.
It is not yet connected to the evaluator or a simulator run.

The pinned prepare_observation(obs,resize_size) function receives raw observations
andreturns a prepared observation plus replay image. The recorder snapshots
rawcamera RGB/normalizeddepth andavailable robotstate before preparation, retains
private prepared/query RGB arrays, andbinds source evidence by strong output-image
identity, matching fingerprints andprepared state. This also supports the temporal
controller's shallow observation forwarding without guessing an older cache epoch.

record_geometry accepts already-captured geometry tuples through an explicit
callback. It snapshots RGB, metric depth, intrinsics andworldpose, with runtime
facts andthe separate geometry query index. It never accesses a simulator or
adds another observation refresh. Query JSONL andprivate NPZ files retain array
hashes, action hashes, camera RGB equality, failed/unknown associations anderrors.
Cache-envelope identity, missing sources/geometry, mutation or failed query remain
conservative. physical_registration_validated is alwaysFalse inthis recorder:
buffer association does not establish calibrated physical correspondence.

## Validation

13focused serverCPU tests passed0.55s;ruffpassed andlocalcompilationpassed.
Tests cover true disabled defaults, output/hook identity, private snapshots across
sensorbuffer reuse, stale/missing/copied/mutated preparation, forwardedqueries,
query/episode resets, foreign cache, incompletegeometry/rawsources, failed
preparation/modelqueries, duplicatecallback andhookownership/restoration.
CUDA hidden,threads1,offline andalltemporary/cache paths project-contained.
No GPU/model/simulator run orproductionbehavior change.

Recorder SHA:
`f2e2c45c24784576c5d052e08f4fcc3f6b5ad4b1bc510b8e59de1819adeb4c5b`.
Test SHA:
`c3593e13310ad2d6a9b71ae305fdc1e6956c7cfcfa889244e70b992d34b61723`.
Local/server hashes match. Files synced to .81 afterread-onlyprocesschecks found
noactive GeoReuse runner there. Original specSHA remainsunchanged.

## Integration Gates

1. Add explicit evaluator flag with no-op defaults. Install observer outside
   temporal, geometry andslot wrappers so itsquery scope includes theexisting
   geometry capture. Restore hooks in reverse installation order.
2. Add an opt-in callback to SameFrameGeometryTracer._capture_current_frames
   using its already-captured tuples; preserve original frame objects/results
   andforce-update count. Do not add asecondrefresh.
3. Record actualruntime image convention, sensorfunction/source identities and
   passive simulator time/state/pose metadata. Sensor epoch andmodel-input RGB
   coherence must be measured; source defaults alone are insufficient.
4. Capture loaded sources before process-local hooks; reject instrumented timing
   inproduction report parsers. Test callback ordering, reset/failure, bothcameras
   andoriginal outputs/defaults, then full containedCPU regression.
5. Check robosuite's import-time logging implementation before aGPU launch:
   macrossource documents external/tmp logging. Ensure newprocess logging stays
   under the run/project root without editing installedlibraries or existing logs.
6. Only then launch a distinct short official/cache-epoch frame-coherence trace
   after freshsevenhostinventory andoccupancyguards. Mirror/verify/compare actual
   model source versus refreshedgeometry; no speculative policyrepair.

All prior coordinate/source audits arecomplete; no repeatcaptures for samples.
Latest production overhead stays+2.39249ms. Registration andneural-error gates
remain open until actualframe/calibration evidence is obtained.
