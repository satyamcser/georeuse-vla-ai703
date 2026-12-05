# Baseline Completion Protocol Proposal

Declared 10 October 2026 before any new baseline measurement. This is a planning
artifact, not a launcher, resource reservation, acceptance-threshold change or
formal Stage 1 certification. No GPU/model/rollout was launched to prepare it.

## Two Separate Decisions

**Engineering coverage:** proposed matched full-inference versus faithful pinned
VLA-Cache evaluation on all ten Spatial tasks, initial-state indices 0 through 4,
seeds 7,11,13. Six sequential cases, 50 episode records each; 150 records per
mode, but only 50 distinct task/state indices per mode. Case order is full/cache
for seed7, cache/full for seed11, full/cache for seed13. All failures remain.

This bounded proposal is a new coverage matrix, not permission to rerun the old
pilot for counts. It is smaller than the pinned evaluator's 50-trial-per-task
default and cannot be represented as full published-benchmark reproduction.
Five states per task is a proposed engineering breadth level, not proof of
statistical adequacy or an accepted quality margin.

**Formal original Stage 1 exit:** still requires an exact reproduction target and
predeclared numerical tolerance/uncertainty/coverage contract. Neither is supplied
by the immutable spec or pinned cache README. Preserve an explicit unresolved
value, not a default passing margin. The proposal JSON has `launch_ready=false`
and `stage1_exit_certified=false`. It cannot authorize or certify a run.

## Fixed Baseline Semantics

- Use the existing pinned OpenVLA-OFT LIBERO-Spatial checkpoint and VLA-Cache
  fork/runtime; same crop, two cameras, 256-pixel environment images, proprio,
  L1 head, eight-action chunks and wait settings as the verified baseline pilot.
  Pin actual checkpoint shard bytes, config, processor, initial-state arrays,
  loaded model/library/runtime code, evaluator and launcher before measurement.
- Full inference has cache disabled; cache condition is faithful upstream.
  GeoReuse is off in both. Corrected cache-epoch is a separately named experiment
  and must not be silently substituted for upstream reproduction.
- Enumerate task/state/seed identities and pin state bytes. Seeds share state
  indices; preserve that dependence. Do not count deterministic timing repeats
  as independent quality trials or pool historical smoke/pilot outcomes.
- Report every planned cell, omissions and exclusions, per-task outcomes and
  paired adverse outcomes. No evaluation-set tuning, expanded reuse pool or
  production/wrist-risk repair belongs in this baseline protocol.

## Timing Contract And Current Implementation Gap

CUDA-synchronized full `get_action` wall time is a model action-chunk query, not
one control step or the full episode. Keep startup queries in raw output. For
the warmed distribution, preserve the existing rule: exclude the first three
process queries and first two queries per task. Keep task and episode/state
association explicit; later episodes do not silently reset a task-level warmup.
Report all-query and warmed P50/P95/P99, query counts, per-episode means, paired
task/state/seed deltas and the complete success/failure accounting. Record I/O
is excluded from query timing, not from the total job duration.

Existing `run_libero_paired_profile.py` accepts only cache-enabled official or
GeoReuse labels and exactly one trial per task. It cannot be used unchanged for
this proposal. Its recorder also lacks explicit episode/state association. A
separate opt-in baseline timing integration must first pass isolated CPU tests
for identity/outputs/config/RNG/counters, reset/episode ownership, exceptions,
timing scope and restoration/default behavior. Existing cache/GeoReuse profiling
and all completed diagnostic captures remain unchanged.

Do not interpret query percentiles from the old pilot's printed episode average.
Do not claim a no-cache/cache speedup based on the GeoReuse/cache overhead report.

## Resource And Launch Gates

The proposal has no validated duration estimate. Estimate the complete workload
and each own job, including import/checkpoint load, renderer reset, maximum-step
failures, analysis, mirroring and release checks. Do not split an expected >1h
job merely to evade the user's approval limit. The full 500-trial-per-mode
benchmark remains a separate larger commitment; no automatic expansion here.

Only a future justified launch can resolve missing physical execution evidence:
fresh seven-host read-only inventory via explicit key, .66 completely excluded,
empty selected GPU/util<=5%, approved memory headroom and host CPU load, immediate
UUID/foreign-PID guard, writable project and unique contained runroots. Use one
physical GPU sequentially for matched conditions; between-condition guards,
failure preservation, runtime freeze, loaded-source pins and exit/release checks
are mandatory. CPU controls alone do not validate duration or GPU behavior.

Current window ends 11 October01:19:33KST; full launch cutoff00:39:33 and tiny
cutoff00:59:33. No implicit renewal. If readiness or time gates fail, report the
exact blocker and retain CPU planning evidence rather than launch a partial
benchmark that cannot support its stated claim.

## Current Outcome

The original decoder-closure tasks are complete. Formal baseline reproduction
remains open. The proposal, tests and basis hashes make the next work precise
without changing the original exit criteria or inventing acceptance thresholds.
No safety, quality parity, FLOPs reduction, novelty or speedup is claimed.
