# Baseline Timing Trace Validator

10 October2026,21:39KST. Working1.109. CPU-only; no GPU/model/renderer,
rollout or training launched. Window still ends11October01:19:33KST.

## Passed Contract

`analysis/stage1_baseline_timing_report.py` independently validates saved traces
from the new opt-in observer. It does not execute policy or simulator code.
Case metadata and original-vector/source fingerprints must be supplied
separately, not recovered from the trace being checked.

The validator requires exact full-inference/cache labels, faithful-upstream
temporal protocol, no GeoReuse intervention, consecutive DEFAULT state indices
and exact task/episode coverage. It rejects duplicate state vectors within a
task, unknown associations, missing/invalid terminal status, changed source or
state pins, Boolean integer substitutions, failed queries, invalid latencies,
reordered/skipped/duplicated rows, schema changes and incorrect counters/warmup.
Duplicate JSON keys and NaN/Infinity constants are rejected during parsing.

Every planned episode retains its outcome denominator, including success=false.
An episode with zero queries has an explicit empty timing distribution, not
zero latency. A whole trace with no queries cannot supply timing evidence.
The report includes all-query and warmed query counts, mean/P50/P95/P99 using
linear-interpolated empirical quantiles, warmup exclusions and per-episode
distributions. Warmup matches the first3 process and first2 task query rule.
No confidence intervals or independent-quality-trial assumptions are introduced.

The CPU CLI reads each raw input once, hashes those exact bytes, writes output
exclusively and requires output under the project. Validation failures create
a negative report with exit1; an existing report is never overwritten. Missing
input/I/O failures still raise normally, leaving raw data untouched; the future
baseline executable must retain its own independent run/failure status.

## Verification And Preserved Evidence

Seventeen new tests pass, plus43 prior baseline observer/audit/protocol/cache
reference cases:60 combined local tests in0.097s, remote in0.241s. Both new
files pass Ruff check/format and local syntax checks. Remote tests use CUDA
hidden, threads1/offline and project-local temp/cache containment. Fixture
executes SHA-verified pinned run_task AST with FAKE environment/episode/model,
not actual inference. No production evaluator/profiler was modified.

Initial two CLI fixture errors from a nonexistent project/tmp directory are
preserved in `stage1_baseline_timing_validator_initial_20261010.json`; the
fixture now creates its own temporary directory beneath project/analysis.
The intermediate import-order lint failure is preserved in
`stage1_baseline_timing_validator_checks_20261010.json`. Final passing record:
`stage1_baseline_timing_validator_checks_final_20261010.json`.

`artifacts/cpu/baseline_timing_validator_synthetic_20261010/` preserves12 raw
input/report files plus manifest. These are clearly SYNTHETIC CPU contract
examples from the fake fixture, NOT baseline results: full-inference/cache
valid reports exit0; missing cache terminal status negative report exits1.
Their loaded-source fingerprints identify the local fixture and pinned task
source only. They are not a server/model loaded-source proof. Do not count
their successes, queries or timing values as experimental evidence.

## Remaining Work

NEXT connect a separate baseline entry with CPU-only fake-evaluator integration
tests: post-setup installation/default off, exact state/checkpoint/loaded-runtime
pins, contained/exclusive outputs, independent failure status, task/outcome
summary joins, diagnostic-channel exclusions and owned cleanup. Keep the existing
cache/GeoReuse production profiler byte-identical. The observer+validator do not
yet constitute that executable or a guarded GPU launcher.

The coverage proposal remains nonlaunchable. Formal reference/tolerance and
statistical adequacy are unresolved; expected duration has not been validated.
No new baseline can be launched from this report or synthetic example. Any
future launch still requires time fit, seven-host inventory and immediate GPU
guards. No repeated decoder/frame/renderer capture is needed here.

Decoder evidence closure remains complete; original Stage1 baseline acceptance
is not certified, expanded intervention is unsupported. Latest corrected
production remains +2.39249ms overhead, no speedup. No neural safety, quality
parity, FLOPs reduction, novelty or full-project completion is claimed.
