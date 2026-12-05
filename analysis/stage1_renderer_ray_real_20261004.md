# Renderer Ray Calibration Contract

Completed 4 October 2026, 14:52:37 KST, in the renewed
14:38:33-19:38:33 KST window. Run
`stage1-renderer-ray-20261004-host81-gpu1-1453` started at
05:52:34 UTC and completed at 05:52:37 UTC. This three-second probe used a
toy MuJoCo scene, two cameras and two image shapes, without a VLA model or task
rollout. The earlier `0631` failure remains preserved as negative evidence.

## Device And CPU Contracts

The UUID guard passed eleven remote CPU tests in 0.45 seconds, covering CUDA
driver initialization/device/UUID failures and visibility remapping. Ruff,
formatting, shell syntax and launcher dry-run passed. One formatting-only blank
line was added after the tests. Local/server probe, test and launcher hashes
matched. The immutable specification hash remains
`3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

The fresh seven-host inventory is
`analysis/stage1_renderer_ray_inventory_20261004_1454.txt` (filename is a label;
actual launch timestamps above govern chronology). Host .81 had 36 cores,
load 0.08 and a writable project. GPU1 had 24,121 MiB free, zero utilization
and no compute occupants. Host .66 was excluded. Immediate launcher guards
passed. A preliminary process check matched its own shell command and deferred
before creating the runroot; the corrected anchored check passed without
stopping any process.

Before creating a GL context, EGL device index1 reported CUDA visibility
ordinal0. Its CUDA driver UUID exactly matched the selected physical GPU1:
`GPU-6d4b2ffe-0f79-57aa-7fc8-c8b0de03ff5c`. This explains why checking equality
of the two ordinals rejected the earlier probe. The UUID check preserves exact
physical-device selection and fails on an unresolved or different UUID.

## Measured Contract

MuJoCo3.2.3 and the audited pinned robosuite binding/calibration sources were
loaded. Raw rendered rows are bottom-up. For raw integer sample indices
`column=c, row=r`, the validated corner-origin OpenCV coordinate is
`(c+0.5, H-r-0.5)`. With the pinned intrinsic matrix and world-from-CV pose,
axial metric depth unprojects into the known world plane.

| Case | Plane Samples | Correct Maximum Depth Error (m) | No Row Bridge (m) | Integer Centers (m) |
|---|---:|---:|---:|---:|
| front128x128 |16,134|0.000001618|0.000001618|0.000001618|
| front160x96 |15,222|0.000001618|0.000001618|0.000001618|
| tilted128x128 |16,139|0.000015400|0.326659389|0.003040749|
| tilted160x96 |15,221|0.000019627|0.352446997|0.004393824|

All four cases passed the predeclared 0.0001 m depth threshold and 1.5-pixel
landmark centroid threshold. Twelve asymmetric landmark measurements had
centroid errors 0.06225-0.42364 pixels. Across 62,716 plane pixels the maximum
world-plane residual was 0.000018110 m. The front-facing constant-depth plane
cannot distinguish the competing axis/center hypotheses; the tilted cases do.
Thresholds were declared before launch and were not changed after observing data.

## Provenance And Limits

Runner1357364 and local SSH session33386 exited zero. The completion check
found the recorded runner absent and GPU1 released: 15 MiB used, 24,121 MiB
free, zero utilization and no compute occupants. All nine launch hashes and
eight loaded source/binary hashes were verified after exit and before further
edits. The full 356,062-byte run mirror is under
`artifacts/remote/stage1-renderer-ray-20261004-host81-gpu1-1453`.
Captured NPZ SHA256 is
`e31e1ffe7ee06611c65396351a2fe5906c61d3f3c4619a4e11fd6c3ddcf7f751`.
Probe SHA256 is
`501c2df9d63d9def3a8227fbc3f710fcf6c24b9a45f3ac67a913ecffcacfcdc0`.
Loaded manifest and scene XML were saved before rendering. No import log
redirection was exercised in this process (`log_redirects=[]`); that observation
is not evidence that the redirect path was exercised.

This validates the pinned renderer/calibration bridge on the toy scene. Task
registration remains explicitly false in the manifest. Historical production
geometry and earlier feature captures are not repaired or relabeled. The next
diagnostic must compose this corner-origin calibration bridge with the tested
integer-center camera/model crop mapping, then establish original source-frame
pose and depth compatibility. Existing0555 raw sensor origins can inform that
audit, but its fresh converted metric arrays still lack witnessed lineage.
Identical2111/0555 input hashes alone do not assign sample poses retroactively.

Registered neural errors, intervention safety and expanded-pool policy changes
remain gated. Latest paired production evidence remains +2.39249 ms overhead;
the renderer contract provides no new speedup or task quality measurement.

