# GeoReuse matched timing preparation, 1 December 2026

The lab initialization witness remains the latest completed GPU work. The
local manifest verified all seven mirrored files, including the preserved
upstream config backup. On `.80`, launcher PID `1770788` and witness PID
`1770800` exited with code 0 and GPU release was verified in
`/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
This wake started zero model, GPU or remote jobs. Local replay tool session
`68584` exited 0 and wrote `runs/geometry-defer-wrapper-20261201T1254Z/component.json`.

## Local changes

- `baselines/vla_cache/run_libero_subset_eval.py` adds a default-off
  `--defer-geometry-correspondence` candidate for the trace-off dynamic
  wrist-risk cache-epoch condition. The geometry action wrapper preserves the
  original callable signature so the timing observer can bind query arguments.
  The subset summary records whether deferral was requested.
- `georeuse/experiments/vla_cache_rollout_geometry.py` stages the prior frames
  for rollback in the opt-in path. A failed action discards its frame promotion
  and pending work. A query without a cache starts a new geometry history.
  Complete inputs still use the same forced sensor refresh, metric conversion
  and projection implementation. Incomplete or unverified pairs retain the
  eager computation.
- `georeuse/experiments/baseline_query_timing.py` supports the GeoReuse
  condition through the same synchronized action boundary, warmup logic and
  initial-state association used for full inference and official cache.
- `analysis/stage1_matched_timing_report.py` checks the candidate declaration
  and original row labels before calling the existing pinned timing validator
  on copied rows. Its matched reducer requires the same seed, task order,
  state indices and denominator in all cases. It retains unsuccessful
  episodes and explicitly counts pairs without warmed timing. It checks trace
  consistency. The runner still has to establish physical pairing, input and
  callable ownership and preserve and report interrupted attempts.

97 unittest cases passed across the query timing, baseline timing entry,
timing report, full-policy launcher and historical source reconciliation
suites. A further 35 pytest cases passed across geometry, selection and
temporal behavior, including Torch-backed input hashing. The first fixture
failed because its episode stand-in used a keyword-only signature while the
pinned evaluator passes positional arguments. The corrected fixture exercises
the pinned task body and all three action wrapper compositions. It checks
timing placement, state and cache history, counters, returns, exception identity,
RNG-derived values and terminal evidence rejection on action failure.

Moving the common report check into a separate module kept the October timing
helper on its recorded SHA-256
`8fe470a0c47f02024f655bec83a2cf6745021a2a8198fce57b9edd62ee302740`.
New local code was not deployed. The eventual comparison requires new source
pins for the observer and evaluator and exact ownership of their wrapper
chains, including the temporal and geometry layers.

## Saved-input replay

The post-change paired replay used the same ten hash-checked dual-camera
captures in alternating order, with 12 warmup pairs and 21 measured pairs per
schedule. All compared selection masks, wrist-risk decisions and KV moves
matched. In the recorded schedule both modes computed 18 correspondences and
the median paired deferred-minus-eager difference was +0.0093 ms/query. The
synthetic primary-only and no-selection schedules measured −0.1343 and −0.2565
ms/query. Capture, rendering and model execution are outside those timings.
The replay SHA-256 is
`49297c3dfaa10aa227d7b9604d425f647bc236d574abc3839c5fac70cd32164d`.
These results support keeping the candidate opt-in. The isolated GPU KV
prototype remains unchanged.

## Remaining comparison gates

The ledger remains 5 PASS and 3 UNKNOWN. Live query ownership and
noninterference, bounded comparison capacity and the final matched protocol
remain open. The guarded full/cache entry and the historical cache/GeoReuse
profiler still do not constitute a single guarded three-condition launch.
The next connection must bind the same observer to the actual action wrapper
installed for each condition, inspect exact original callable bindings and
validate per-condition containment without promoting the existing CPU fixture
to live evidence.

For planning, the smallest matched engineering smoke can use the first cell
of the declared matrix, Spatial task 0, seed 7 and default initial state
index 0, once per condition. The upstream step ceiling is 220, with 28 nominal
model queries at eight actions per query. Historical successful episodes took
7–11.43 seconds of progress-display time. The verified initialization-only
wall time was 277.7 seconds, separate from the 91.3-second copy phase and its
independent staging audit. One fresh copy per condition would need
47,817,478,197 bytes for checkpoint files alone. These measurements provide
planning inputs, not an end-to-end upper bound. Bind and enforce an explicit
sequential timeout, scope and fresh storage check before scheduling even the
smoke. One cell can support descriptive paired timing and outcomes only.
Formal acceptance criteria remain absent. The latest measured production
comparison is still GeoReuse +2.39 ms/query with 24/24 successes for each arm.
