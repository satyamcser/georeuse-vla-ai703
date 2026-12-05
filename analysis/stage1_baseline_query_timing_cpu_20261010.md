# Baseline Query Timing CPU Foundation

10 October 2026. Working version1.108; authorized window ends
11 October01:19:33KST. No GPU/model/renderer/rollout/training was launched.

## Result

The separate opt-in observer `georeuse/experiments/baseline_query_timing.py`
passes25 new CPU cases and43 combined cases locally and remotely. This is an
observer foundation, NOT a connected baseline executable or a measured baseline.
The existing production profiler and immutable specification remain unchanged.

The default factory returnsNone before source inspection, allocation or hook
installation. Enabled observation requires exact loaded Python function-chain
source hashes before hooking run_task/load_initial_states/run_episode/get_action.
Installation rolls back on failure; close restores only hooks it still owns.
Retained aliases become pass-through after close. Foreign replacements are
preserved, and ownership changes invalidate the diagnostic.

## Association And Timing Contract

- Explicit full-inference/cache label must match the existing configuration.
  No cache object is needed to associate full-inference action queries.
- DEFAULT initial states only: the original loader runs once; its first planned
  state vectors are fingerprinted by shape, dtype and bytes. The actual vector
  passed to each episode must uniquely match its planned episode/state index.
  Duplicate vectors, missing states, mutation, custom state tables or unsupported
  contexts invalidate evidence without repairing policy behavior.
- Each query records task/seed, episode call index, witnessed initial-state
  index/fingerprint, process/task/episode query indices and timing validity.
  Episode query indices reset at episode boundaries; process/task indices do not.
- Warmup excludes the first three process queries and first two task queries,
  matching the existing production timing rule, not restarting each episode.
- Synchronization and nanosecond clock bracket the original action call once.
  Diagnostic serialization/writes are outside the measured interval, but their
  overhead is not claimed to be zero. Synchronization may change scheduling.
- Configuration snapshots and callable ownership are checked. Unknown
  associations, exceptions and invalid clocks remain explicit; a final status
  invalidates the complete trace after any diagnostic failure. A later parser
  must require that final status rather than accept individual rows alone.
- Policy results and original exceptions retain their identity. Diagnostic
  counters are separate; the observer does not set RNG, configuration, actions,
  initial states or policy counters. Sink failures remain available through the
  controller status; the future executable must persist failure status separately.

Initial-vector fingerprint association is NOT proof of simulator reset state,
sensor origin, physical RGB/depth coherence or episode independence. This module
does not inspect model tensors, change a pruning policy or certify acceptance.

## Verification

The test fixture executes ONLY the SHA-verified pinned evaluator run_task AST:
`b265b241a608138ce09a4426312fe6eb32a6327af2c1b45377677c6723ec1cf8`.
It uses fake environments, episode/action functions and initial vectors. No
actual simulator, renderer, checkpoint or model forward is involved.

Twenty-five new cases cover default no-op, actual pinned task scheduling,
two episodes, both modes, state uniqueness/mutation/short tables, query indices,
warmup, output and exception identity, configuration and both Python RNG streams,
failure/status handling, timing-write separation, partial installation rollback,
active-close guards, owned restoration, foreign/deleted hooks and closed aliases.
Combined verification includes8 baseline audit,6 protocol and4 existing cache
reference/timing cases:43 passed locally in0.058s and remotely in0.170s.
Ruff check/format and local syntax checks passed for both new files.

Remote CPU used CUDA hidden, single-thread/offline settings and project-local
TMPDIR, Python/XDG/Ruff caches. No temporary/cache write outside the authorized
remote root was requested. Initial lint failures are preserved in
`stage1_baseline_query_timing_checks_20261010.json`; final passing tests, source
hashes and lint results are in
`stage1_baseline_query_timing_checks_final_20261010.json`.

## Remaining Gates

NEXT: a separate baseline entry and strict saved-trace validator with CPU tests,
explicit protocol/state/checkpoint/loaded-runtime pins, independent failure
records, denominator/warmup/episode validation and contained logging. It must
leave the cache/GeoReuse production profiler unchanged and reject unsupported
instrumentation. This observer is not yet connected to such an entry.

The300-record coverage proposal remains launch_ready=false. Formal benchmark
reference/tolerance/statistical adequacy and expected duration remain unresolved.
Before any new actual baseline, verify those launch dependencies and current
GPU/deadline guards. Do not rerun completed decoder/frame/renderer captures.
Requested decoder closure remains complete; formal original Stage1 acceptance
is still open. Expanded intervention remains unsupported. Latest corrected
production result remains +2.39249ms overhead, no speedup. No neural safety,
quality parity, FLOPs reduction or full-project completion is claimed.
