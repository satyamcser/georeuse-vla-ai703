# Same-Query Frame And Feature Capture

## Outcome

Distinct missing-contract diagnostic completed on4October2026,
15:27:47-15:28:45KST,58seconds,exit0. Official/cache-epoch task0seed7 succeeded
1/1. This instrumented observation run is NOT production latency or an
independent quality trial. No additional model forward or geometry refresh;
the observers snapshot already-computed values at existing boundaries.

Runroot: `/rhome/satyam/projects/georeuse-vla/runs/stage1-joint-frame-feature-20261004-host81-gpu1-1528`.
Local full raw mirror131,788,867bytes:
`artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528`.
New CPU validator: `analysis/stage1_joint_capture_report.py`.
Validated JSON: `analysis/stage1_joint_capture_validated_20261004.json`.

## Contracts And Noninterference

- Joint scopes on actual pinned CPU cache/sensor implementations with a fake
  renderer/model preserve actions, key/value tensors, sampling/render counters,
  output identity and NumPy/Torch RNG. Failure/mutation remains unknown until
  reset. Default-disabled production behavior is unchanged.
- Diagnostic-only physical EGL binding requires the selected CUDA index.
  The driver UUID verifies EGLindex1/CUDAvisibleordinal0 as
  `GPU-6d4b2ffe-0f79-57aa-7fc8-c8b0de03ff5c` BEFORE rendering context creation.
  The profiler imports twice; same-process rechecks verify owned evidence
  without overwriting it. Unknown/tampered/deleted/source-changed evidence fails.
- All10 frame/cache/feature episode-query identities, camera order, action
  fingerprints, private NPZ fingerprints and tensor files/layouts validated.
- All20 camera-query samples have witnessed original RGB/normalized-depth
  origins AND fresh RGB/typed metric-depth conversion origins. Fresh conversion
  output fingerprints match actual saved geometry depth arrays20/20.
- Pixel inputs1x12x224x224, vision1x512x2176 and projected1x512x4096 are BF16.
  ALL10 queries for EACH of these three tensors are exactly equal to2111;
  all10 actions and prepared model RGB pairs also match. This supports observer
  noninterference only, not cross-run pose assignment or neural reuse safety.
- Final full contained CPU suite465tests+67subtests20.46s passed;13 focused
  evidence tests9.14s passed;Ruff/format/shellsyntax passed. Previous452/447suite
  XMLs and a failed analyzer depth-field schema test are preserved. Corrected
  analyzer uses the actual `geometry_<stream>_depth_m` field.

## Frame Evidence

Original sensor invocation age2-20ms(mean11ms) in simulation time; fresh RGB
age0 for both cameras. Primary camera pose unchanged. Wrist position change
mean0.002097523m/max0.004034957m and rotationmean0.001420586rad/max0.004994049rad.
ALL20 original-versus-mandatory-fresh RGB and metric-depth samples still differ;
current passive state matches10/10, which does not remove sampled-origin lag.

The composed toy-renderer ray mapping reproduces all four saved cases. Loaded
task calibration and sampled fresh camera poses agree20/20. Static-world
source-to-fresh camera reprojection is essentially zero for primary and
mean1.629149/max14.917092modelpx for wrist; this is not observed optical flow.
Per camera585640source-crop pixel observations: primary585640target-in-crop,
wrist572023target-in-crop/13617excluded. These repeated pixel observations are
not distinct tokens, FLOPs, or verified visible/dynamic correspondences.

Historical0555freshmetric lineage remains UNKNOWN20/20. The new20known pairs
belong ONLY to1528. No historical2111features acquire new pose provenance.

## Provenance And Release

Fresh read-only seven-host inventory
`analysis/stage1_joint_capture_inventory_20261004_1527.txt` plus immediate guards
passed: .81CPU0.62/36cores,selectedGPU1empty/24121MiBfree/0%. Excluded.66 absent;
other processes untouched. All35launch hashes and19unique actually-loaded
source files across all trace records/device manifest verified BEFORE edits.
Loaded snapshots under `artifacts/remote/joint_capture_loaded_sources_20261004`
also hash-match19/19 locally. Earlier header-only check covered11, notall19.

Runner1443597 and localSSHsession70866 exited0. SelectedGPU1 released:
15MiBused/24121free/0%,no compute applications at the final read-only check.
No active own GPUjob/test/session after final evidence mirroring.

AnalyzerSHA `e93a02a87df7c3709d50e9df9b190db17d5e5f8ee63c21b220dd4f5ac5153acf`.
ValidatedJSONSHA `a6d7b6201d2bdcb3436890efdc6d51c3d63b8acacbe85d7560e3e979ad64ba15`.
DeviceguardSHA `b1c46bade6b2529a165ad995770ca41a312db30583237fdc1b6bb58222a90d51`.
Original immutable specification SHA remains
`3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

## Remaining Gate

Same-query original-frame/feature lineage is now validated. Captured features
still represent ORIGINAL model inputs, not refreshed geometry RGB. No refreshed
geometry feature reference or fresh decoder/KV reference was computed. Task
landmark/ray residuals and patch visibility/dynamic alignment remain unmeasured.

NEXT CPU-only protocol/contracts for physically mapped PREVIOUS/CURRENT MODEL
QUERY feature comparisons using this existing1528capture, with original sampled
poses/depth/epochs and known source conditioning. Separate camera-static
projection, depth/visibility exclusions, patch-footprint approximations and
actual feature error. Preserve unfavorable data and report all denominators.
Do not call historical full-frame/crop-free correspondences physically registered
or treat refreshed geometry arrays as the feature source. A deeper isolated
fresh reference needs separate noninterference tests before inference.

No intervention/evaluation-set tuning or additional capture is justified merely
for more samples. Production remains unchanged; latest measured paired result
is still +2.39249ms overhead, NOT speedup. This finishes a diagnostic contract,
not Stage1 or the full research specification. Authorization ends19:38:33KST.
