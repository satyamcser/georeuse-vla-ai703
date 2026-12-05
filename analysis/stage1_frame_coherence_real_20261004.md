# Real Model/Geometry Frame Coherence Diagnostic

Completed 4 October 2026, 04:55:08-04:56:00 KST (52 seconds).
Official VLA-Cache, explicit cache-epoch control, task0/seed7, one successful episode.
This was observation-only instrumentation, not production latency or a policy repair.

Run: `stage1-frame-coherence-20261004-host81-gpu1-0455` under the authorized remote
project `runs` directory. Full local mirror:
`artifacts/remote/stage1-frame-coherence-20261004-host81-gpu1-0455` (54,722,188 bytes).

## Findings

- Ten model queries, twenty camera samples; all ten source associations known.
- All ten private NPZ files and every saved array content fingerprint verified.
- Model-source and freshly captured geometry RGB differ in all20/20 camera samples.
- Model-source normalized depth, converted using actual extent/znear/zfar and the
  pinned float64 formula, differs from fresh geometry metric depth in all20/20.
- Before preparation versus after the existing geometry refresh: same simulation
  time and exact passive qpos/qvel/camera position/orientation values in all10/10.
  This does not date cached camera sensor observations or prove their source age.
- Actual loaded IMAGE_CONVENTION is `opengl`. Actual camera sensor and calibration
  helper files match the earlier source audit: sensor rowstep+1 and corrected
  OpenCV calibration axes. A physical calibrated landmark/ray bridge is still not
  validated. RGB inequality is not proof that the axis convention caused it.
- All10/10 action hashes and both-camera model-query RGB fingerprint pairs match
  the earlier2111 vision/projector capture, with query identities explicitly checked.
  This provides deterministic subset output evidence, not general quality parity.

| Quantity, mean over ten queries per camera | Primary | Wrist |
|---|---:|---:|
| Mean absolute RGB channel difference, uint8 units | 0.731021 | 3.698241 |
| Maximum RGB channel difference | 192 | 188 |
| Mean absolute metric depth difference, meters | 0.002751201 | 0.001170387 |
| Maximum metric depth difference, meters | 2.335408138 | 0.142469412 |
| Mean RGB difference after vertically flipping model-source RGB | 57.914395 | 68.128067 |

These are whole-image element comparisons, including occlusion/background pixels,
not selected-token or registered neural-feature errors. The vertical-flip comparison
does not test whether both raw arrays require a common bridge to calibration axes.
Preserve the large unfavorable depth tails; no outlier deletion or eval tuning.

**Registration gate remains failed/unverified.** Existing2111 feature tensors can
be tied to matching query RGB, but their raw sensor image/depth/pose epoch still
cannot be assumed equal to the forced-fresh geometry epoch. Do not label an
unregistered feature difference as geometry-conditioned neural error, or silently
change the faithful/corrected production baseline.

## Resource And Provenance

Fresh seven-host read-only inventory saved in
`analysis/stage1_frame_coherence_inventory_20261004_0456.txt` (embedded actual UTC
time19:54:44). Host .66 excluded. Selected .81GPU1 RTX3090 had24121MiBfree/0%, no
compute occupants; CPU1.19/36. Existing immediate guards passed. Other processes
were untouched.

Runner4130832 and local SSH session68935 exited0. Post-run read-only check:
.81GPU1 15MiBused/24121free/0%, no compute occupants then. No active own GPU job.
All27 launch source hashes and9 distinct actual loaded source-file hashes verified
before subsequent analysis edits. Pinned upstream and immutable original unchanged.

Recorder SHA: `720cefd7b99603b7ac7682c652637618e1281ab8bbb4a2af6edd151bd9ac017f`.
Launcher SHA: `5a61e489623cec181a5487df066acb58e134f3c30c438bcf44a68e7273888655`.
Validated analyzer SHA: `6fd6830e36a30280c5a919eb7d0af48439f1427e142c604a998c35e68b574f5f`.

The import logging guard was enabled; no robosuite-import log appeared in this
run. The source-level legacy destination was guarded, but this does not prove
an actual file-handler redirect was exercised. Upstream checkpoint initialization
still reported its normal config backup/update under the project checkpoint;
these are existing initializer writes, not observer writes. No claim that the
entire initialization leaves checkpoint configuration untouched is made.

## CPU Validation And Evidence

Passive depth/pose/preparation facts and containment tests:23passed0.53seconds.
Analyzer focused checks:4initial tests0.30seconds, plus complete-report/reference
identity regression in final suite. FULLserverCPU335tests+67subtests12.90seconds.
CUDA hidden, thread counts1, offline, project-contained temporary/cache paths.
Changed runtime/analyzer ruff and shell syntax/dry-run passed; one test-only line
wrap was fixed after the final full suite and its lint rechecked.

Raw CPU outputs are preserved separately:
`analysis/stage1_frame_coherence_real_server_20261004.json` is preliminary, with its
original analyzer hash. `analysis/stage1_frame_coherence_real_validated_20261004.json`
adds matched query/action/input identity checks and current analyzer hash. They
contain full per-query/camera counts and unfavorable results, not only averages.

## Next Work

CPU-only inspect the exact loaded MujocoEnv/Observable/renderer/step source
contracts and the saved raw robot-state/pose/depth evidence to explain what the
returned control-step sensor observation timestamps mean. Distinguish source
sampling age from current simulation time; do not infer an exact lag from RGB
inequality. Ground the OpenGL-to-calibration bridge separately. Use saved data
first, no duplicate coherence/feature capture merely for extra samples. If a
specific missing timestamp/landmark contract requires a future distinct capture,
test noninterference first and require a fresh seven-host inventory and guards.
No geometry-indexed neural error or production speedup claim yet; latest actual
production comparison remains +2.39249ms overhead.
