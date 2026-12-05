# Temporal Protocol Three-Hour Work Plan

Window: 3 October 2026,16:21:44-19:21:44 KST (07:21:44-10:21:44 UTC).
User explicitly requested another three autonomous hours, similarly to the prior
window. This renews short inference/profiling/validation authorization only;
training and individual jobs expected over one hour still require approval.

## Starting State

No active GPU job. Latest actual production comparison retains official24/24 and
GeoReuse24/24 successes on the subset, matched overhead+3.314ms, no speedup.
179tests+53subtests passed. Original specification remains immutable; working1.72.
Pinned temporal bookkeeping audit is CPU-only: previous images equal current
images, not previous-query cache epochs. Do not silently replace the baseline.

## Schedule

| Time KST | Task | Resource | Evidence |
|---|---|---|---|
| 16:21-17:05 | Implement opt-in frame-epoch diagnostic/control; reset, chunk, mutation and two-camera tests | CPU | Tested source, explicit protocol labels |
| 17:05-17:35 | Trace actual current/previous/cache-epoch model inputs in short faithful and corrected runs | Idle GPU inference; CPU analysis | Pixel/tensor hashes and differences, cache epochs, source pins |
| 17:35-18:40 | If supported, paired corrected-temporal official versus GeoReuse validation; compare faithful evidence without conflating protocols | Idle GPU; concurrent independent CPU analysis | Matched quality/latency/mask report, negative outcomes retained |
| 18:40-19:21 | Analyze geometry-recoverable opportunities beyond static masks; summarize and mirror all evidence | CPU, optional tiny checks before19:10 | Original-goal interpretation and next boundary experiment |

Times are allocations, not guarantees. Do not rerun completed probes simply to
fill time. If no safe GPU exists, continue code/tests/offline analysis and retry.

## Protocol and Safety

- Local writes within `/home/satyam/Documents/AI.703`; remote project writes only
  `/rhome/satyam/projects/georeuse-vla`. Never affect other projects or processes.
- Exclude .66 entirely. Before any GPU use inventory seven other hosts via explicit
  key, read-only SSH. Selected GPU: no compute occupants,<=5% utilization,
  >=23000MiB free RTX3090 or>=37000MiB free A6000; CPU load<=75% logical cores.
- Recheck immediately before launch and between conditions; use idle/foreign-PID
  guards. Do not kill, stop, renice or restart any other's process. Unique run roots.
- Preserve immutable upstream source and faithful baseline. Corrected protocol is
  an opt-in local wrapper named `cache-epoch`, default `faithful-upstream`.
- Images must correspond to the previous MODEL QUERY, not previous control step;
  initial queries/cache resets clear history. Save private image snapshots only
  after a successful query produces cache state. Test both cameras and mutation.
- Real-input traces are diagnostic/instrumented, not production latency evidence.
  Record actual preprocessing/static-detector inputs, not just stub observations.
- Preserve forced fresh geometry sensors, risk policy and transport semantics.
  Negative or failed quality outcomes are results, not reasons to hide or tune on
  the same evaluation set. No full-research completion/novelty/speedup claims yet.
- Freeze synced runtime while a GPU job runs. Capture source hashes/manifests,
  mirror results and verify own runner exit/GPU release before runtime edits.
- All server temps/caches inside project; CUDA hidden and threads1 for CPU tests,
  pytest unique `--basetemp` and project cache_dir; offline where possible.
- Stop full-profile launches18:50KST; tiny checks19:10KST; every launch must fit
  expected completion before19:21:44. At expiry stop new work and summarize.
- Existing heartbeat every10minutes; notify meaningful launches/results/blockers
  and window end, otherwise quiet. Do not create a duplicate automation.

## Task State

1. New authorization/window recorded. Preparing diagnostic/control implementation.
2. Opt-in temporal wrapper and explicit runner/report protocol labels implemented;
   fullCPU187tests+53subtests,host81focused11tests,ruff/shellsyntax/dryrun pass.
3. Seven-host inventory16:31KST selected empty .81GPU0,CPU0.05/36. .80 occupied
   by others,untouched. ACTIVE faithful diagnostic launched16:32KST,PID2326621,
   stage1-temporal-faithful-diagnostic-20261003-host81-gpu0-1633,expected5-10min,
   seed7/tasks0/1/2/9 official+GeoReuse,temporaltraceON. Freeze runtime,monitor exact
   run; mirror/analyze/verify exit/GPUrelease/11hashes before any changes/newrun.
4. FirstGPU0 attempt safely deferred exit3 before model loading due transient
   compute occupants2323814/2323830. No process changes; partialrun mirrored.
   NEW inventory16:34selected .81GPU1empty24121MiBfree/0%,CPU0.62/36. ACTIVE retry
   stage1-temporal-faithful-diagnostic-20261003-host81-gpu1-1635,PID2332644,
   verifiedrunning/model loading16:35. Inspect THIS run first; previous1633 exited.
5. Faithful real official condition completed4/4tasks,52queries/48cachedqueries;
   all96static-camera samples current==previous and previous!=cache-epoch image;
   all48modelBF16pixel tensors changed. GeoReuse deferred,rootexit3. Fullmirror,
   explicitpartialreport saved;11hashes verified,runnerexited/GPUreleased.
6. CPUguard deferral was overconservative nproc inheritedOMP1,reported1 vs36actual
   cores,load1.16. Fixed independentcapacity read;75%threshold unchanged,1test/
   shellsyntax/ruffpass. Analyzer9tests pass. Do not silently overwrite partialrun.
7. Separate corrected-cache-epoch diagnostic launched16:44KST on .81GPU1,
   stage1-temporal-corrected-diagnostic-20261003-host81-gpu1-1644,PID2359987,expected5-10min.
   Fresh7hostinventoryCPU0.72/36,GPU24121free/0%/empty;source12hashes including
   launcher. Freeze runtime,monitor exactcorrectedrun,mirror/report/verifyexit.
8. Corrected diagnostic COMPLETEexit0:official4/4GeoReuse4/4,51/52queries,47/48
   cachedqueries,94/96camera samples. All190previouspreparedimagesmatchcacheepoch,
   zero samecurrentimage comparisons;actualmodeltensorschanged47/47and48/48.
   Fullmirror/reports/combinedvalidation saved;12hashesverified,PID2359987exited,
   GPUreleased15MiBused/24121free/0%,no computeoccupants. FullCPU197+53subtests
   pass4.24s. Next explicitcache-epoch productiontraceoffpairedcomparison,
   freshseven-hostinventory,expected15-20min,newroot;faithfulevidence separate.
9. Corrected production paired run1652 COMPLETE17:07:03KST, verified18:14;
   official24/24,GeoReuse24/24,12cases/48episodes validated. Warmed means205.973/
   208.323ms, matched overhead+2.39249ms, still no speedup. All12hashes verified,
   runner2378017exited0/GPUreleased,fullmirror/report saved. No activeGPUjob.
   Different protocol/GPU from earlier faithful result; keep separate, no causal
   trend claim. Remaining work geometry beyond-static-pool/cache-boundary CPU
   analysis and durable handoff, no duplicate completed diagnostics/profiles.
10. Offline historical geometry-pool audit implemented with exact restricted-join
    replay and collision/attention exclusions. New corrected single-task0/seed7
    diagnostic1828 completed49s,exit0,success1/1,10queries/9cached;all18temporal
    camera samples aligned,18geometryjoins reproduced. All14hashesverified,
    ownrunner2611309exited/selectedGPUreleased. No runtime policy expansion.
11. Corrected source-attention-excluded shadow pool targets152.89primary/47.11wrist
    versus restricted112.22/32.11,with wrist0.67target losses preserved. Geometric
    opportunities, not neural safety or latency savings. FullCPU208+53subtests pass;
    explicit cache-boundary shadow protocol prepared. Remainingwindow: consolidate
    visualization/provenance/handoff; no repeat experiments or speculative intervention.
12. CPU cache-write/pruning contract audit COMPLETE18:56KST. Actual partialwrites,
    storage-aliasing reconstruction and its old-state updatecalls, append/crop,
    isolated pruning positions verified. Seven focused integration tests; fullCPU
    215tests+53subtests passed3.62s/ruffpass. Raw loaded-library snapshots/hashes
    and report saved; shadow hook contract refined. No production/library edits,
    model/simulator/GPU use or ledger integration. Remainingwindow final status
    and provenance only; no new experiments, stop19:21:44KST.
13. Final provenance/process checks19:11KST passed:12production/14diagnostic
    sourcehashes,loadedlibrarysnapshots,localinputhashes,originalSHA allmatch;
    fourknownrunners absent/.81GPU1idle/no computeapps reported. Handoff prepared
    `analysis/stage1_temporal_three_hour_window_handoff_20261003.md`.
    No new work/experiments/tests planned; remainingautomation expiry notice only.
    Authorization ends19:21:44KST; next research implementation requires renewal.
