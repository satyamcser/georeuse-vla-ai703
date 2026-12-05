# GeoReuse geometry optimization handoff

First automation wake completed at approximately 08:34 UTC on 1 December 2026.
No owned GPU job launched. Latest recorded Stage 1 witness was host .68 PID
2922864, run `/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-gpu-init-20261019T0640Z`,
exited with code 1 and GPU release recorded. No owned Python or micromamba
process was reported on the responding hosts whose process queries completed.
No matched inference, model initialization, or GPU KV copy was attempted here.

## Finding and code

The real sensor-origin record observed differences in 20/20 model raw RGB
samples and compared metric-depth arrays across both cameras. Model RGB and
raw normalized depth came from earlier sensor invocations, even when current
simulation state and time matched at the later geometry refresh. Converted
metric-depth lineage was incomplete. A separate refresh check rejected all
192 raw camera samples as substitutes. Retain the existing forced refresh,
metric conversion, camera pose, and token orientation.

Added a default-off `defer_correspondence` option to
`georeuse/experiments/vla_cache_rollout_geometry.py` and tested epoch advancement,
reset, missing previous frames, memoized masks/moves and exception rollback.
The opt-in path captures both frames at the original point and computes each
stream at its first join. Trace/observer modes and incomplete input retain eager
behavior. The production runner still uses the default eager mode and its
hash is unchanged. Historical evidence and pins are unchanged.

`analysis/geometry_defer_saved_replay.py` replayed ten captured dual-camera
queries and 18 matching selections. NPZ archive and individual array
fingerprints were verified. Both variants produced identical selected masks,
risk decisions, and KV moves within each case. The replay used the actual
archived selection schedule first, then separately removed wrist selections,
and finally removed all selections. The latter two are synthetic schedules on
the same real captures.

| Schedule | Geometry calls eager / deferred | Median paired change, ms/query |
| --- | ---: | ---: |
| Recorded | 18 / 18 | +0.0028 |
| Primary only | 18 / 9 | −0.1362 |
| No selections | 18 / 0 | −0.2677 |

21 measured alternating-order pairs per schedule, with 12 warmup pairs.
Only CPU component replay was timed. Rendering, capture, model and CUDA were
excluded. Exact samples are in `runs/geometry-defer-20261201/component.json`
(SHA-256 `f0562225aa26e0c98c88ab7fdf0669fb64a10f7ed9a067c4f8143ad686474fe6`).
The focused geometry, correspondence, frame coherence, and selection suites
passed 61 tests. Candidate tracer SHA `cc70b658acd83791c2e2453d1bf0ec886ec53a512cabf473aef051cbe0dcb407`.
Keep deferral default-off because recorded demand left it no work to skip.

## Resume here

Do not rerun the completed deferral replay unless code changes. The apparent
duplicate projection calculation has already been measured independently in
`analysis/stage1_calibration_cpu_20261003.md`: dropping it saved about 0.032 ms
for both cameras on CPU. The larger target is avoiding unused observation
packing after the mandatory camera refresh. The pinned robosuite
`environments/base.py` implementation of `_get_observations(force_update=True)`
first updates all observables and then creates copies and concatenated modality
arrays. Geometry only reads four camera keys. Check the actual LIBERO dispatch
and preserve the exact full observable update, sensor ordering, delay/filter
state, observation cache, error behavior, and camera values. Prototype reading
only the needed camera outputs after the full update under an opt-in pinned
implementation check, then measure component savings. Do not bypass the
observable scheduler or substitute stale model inputs. Keep an eager fallback
when dispatch or observer assumptions are unverified. If packing savings are
small, record that result and investigate redundant geometry or measurement
scope before starting another rollout.

Fresh lab inventory: .79 had idle GPUs 1 and 3 but load 31.32 on 36 cores.
.62 had idle GPU 2 with 48,533 MiB free but load 111.23 on 64 cores. .81, .68,
and .80 had no suitable device, .82 reset SSH, and .28 was overloaded and busy.
The next wake should recheck availability before any permitted launch.
The October 27 status has the corrected 41 runtime and 54 full-policy source
declarations, with no accepted corrected live witness. The gate ledger remains
open, and no formal acceptance contract has been identified.
