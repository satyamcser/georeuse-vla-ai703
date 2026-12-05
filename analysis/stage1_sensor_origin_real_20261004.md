# Real Sensor-Origin Coherence Diagnostic

Completed 4 October 2026, 05:54:48 KST. Run
`stage1-sensor-origin-coherence-20261004-host81-gpu1-0555` on .81 GPU1 started
05:53:51 KST, lasted 57 seconds and exited zero. Official VLA-Cache/cache-epoch,
task0/seed7, one successful episode. This is instrumented evidence, not latency.

## Gates and Noninterference

Explicit `--sensor-origin-trace` requires the existing frame-coherence trace;
default None returns before importing or inspecting the sensor controller.
Hooks attach after existing environment creation and before episode reset/wait
steps. Reset sampling is deliberately unobserved; new source-pinned hooks install
after reset, and only subsequent actual sensor calls acquire known origins.
Registry replacement, unsupported aliases and partial failed resets stay unknown.
Hooks close on all evaluator exit paths without closing or changing the environment.

Preparation binds the existing raw arrays before private copying. Geometry origins
are read through the existing mandatory refresh callback; there is no extra
sample, simulation forward, model forward, RNG call or policy intervention.
Production timing reports reject the sensor-origin manifest flag.

CPU gates: 53 focused tests plus5subtests passed1.49s; full contained offline
CPU suite370tests+67subtests passed13.76s, Ruff/shell syntax/dry-run passed.
After observing the metric-depth exclusion, additional focused origin report/
integration tests passed16cases0.58s, including that exact exclusion. Full-suite
XML was preserved before those additional analysis-only checks.

Fresh read-only seven-host inventory selected .81GPU1: RTX3090,24121MiB free,
0% utilization, no compute occupants, CPUload0.42/36. Existing immediate guards
passed; .66 was not contacted and other processes were not modified. The inventory
is `analysis/stage1_sensor_origin_inventory_20261004_0554.txt` (embedded UTC is
the actual inventory timestamp).

Runner82474 and local SSH85096 exited; full55,336,266-byte mirror including
launch log completed. GPU1 released15MiB used/24121MiB free/0%, no compute apps
at the completion check. No own active GPU/test/session remains.

All32launch hashes verified BEFORE further edits. Thirteen unique actually
loaded source files across ALL trace channels were verified and mirrored under
`artifacts/remote/sensor_origin_loaded_sources_20261004`; path/hash manifests
are in `analysis/stage1_sensor_origin_loaded_source_*_20261004.*`. The earlier
ten-file check covered frame/sensor channels only; the final thirteen-file check
also covers model/cache headers. Immutable original specification is unchanged.

## Measured Evidence

Ten consecutive successful queries,20camera samples; all ten preparation/query
bindings and all private NPZ/content fingerprints verified. All20model raw RGB
and normalized-depth origins are known; RGB/depth share the same witnessed sensor
call. All20refreshed RGB origins are known, with unchanged passive state across
each original sensor invocation.

| Evidence | Primary | Wrist |
|---|---:|---:|
| Known RGB source/fresh pairs |10/10|10/10|
| Raw invocation age at preparation, min/mean/max |2/11/20ms|2/11/20ms|
| Fresh RGB invocation age at geometry lookup |0ms|0ms|
| Camera position change, mean/max |0/0m|0.002097523/0.004034957m|
| Camera rotation change, mean/max |0/0rad|0.001420586/0.004994049rad|
| Proven converted metric-depth lineage |0/10|0/10|

These are simulation-clock invocation ages and sample-time passive camera-array
differences, not wall-clock inference overhead or calibrated image displacement.
This run observed2ms increments through20ms, rather than the earlier synthetic
48ms example. No claim that age alone explains every image/depth difference.

All20model raw RGB and converted-depth comparisons differ from fresh geometry.
Current preparation/fresh passive simtime and state remain equal10/10; the new
sensor invocation records, not that current-state equality, establish the older
raw sampling times. Actual convention is opengl. All10actions and10model RGB
pairs match the prior2111vision/projector run with query identities verified;
this deterministic repeat is not an independent quality trial.

## Preserved Unknown

`_capture_calibrated_frames` copies the observation mapping and replaces each
camera's normalized depth entry with a private float64 metric-depth array before
the existing callback. The observer correctly rejects that new object's lineage.
Known refreshed RGB origins therefore do NOT silently turn those metric arrays
into witnessed raw-depth bindings. The first conservative report returned zero
fully paired origins; its JSON is preserved. The validated report reports20known
RGB pairs while retaining ZERO fully paired RGB/metric-depth origins.

The calibrated OpenGL/CV pixel-center/ray bridge also remains unverified. Older
2111feature tensors cannot acquire these new sample-pose records retroactively
merely because action/RGB hashes match. No registered neural error, action safety,
FLOPs, quality parity, causal latency gain or speedup is established.

## Artifacts and Next Work

- Preliminary `analysis/stage1_sensor_origin_real_20261004.json` retained.
- Validated `analysis/stage1_sensor_origin_real_validated_20261004.json`.
- Analyzer `analysis/stage1_sensor_origin_report.py`, seven focused contracts;
  SHA`ab90c89ccd35da21869271856f580abfabab114cbee87fe265240a7100467d84`.
- Validated JSON SHA`345a2bd87ca933553c73e2f3023604c146b9659e4f0e6f18de7bd307f3e71e02`.
- Full integration XML SHA`63ff5bd16c1534368a415a93b7b08cfa02b22bd0b962c64d706fc0c72916cf8b`.

Next use CPU/source contracts to establish an explicit, observation-only typed
normalized-to-metric conversion lineage hook; preserve default behavior and the
single existing refresh. Separately ground actual renderer/CV axes and pixel
centers with a tested landmark/depth-plane contract, not JPEG coordinate ramps.
A distinct tiny renderer diagnostic is justified only after CPU gates, fresh
inventory and deadline fit; it need not load a model or repeat this episode.
No speculative expanded-pool intervention or baseline repair. Latest production
remains +2.39249ms overhead; positive speedup is still outstanding.
