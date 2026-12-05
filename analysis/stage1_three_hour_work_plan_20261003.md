# GeoReuse Three-Hour Work Plan

Window: 3 October 2026, 13:16:22-16:16:22 KST (04:16:22-07:16:22 UTC).
User authorization: plan and work autonomously during this window without repeated permission.

## Starting Evidence

Stage 0 is complete. Latest production same-GPU profile: official VLA-Cache
24/24 successes, GeoReuse 24/24; warmed full-query mean 213.99 vs 222.45 ms;
matched episode mean GeoReuse overhead +8.57 ms. Timing repeats are not
independent quality trials. The full original research program remains in scope.

## Schedule

| Time KST | Work | Resource | Reviewable output |
|---|---|---|---|
| 13:16-14:00 | Inspect runtime costs, benchmark Python bookkeeping and transport copies, implement a scoped optimization | Local/server CPU | Cost evidence, source changes, focused equivalence tests |
| 14:00-14:45 | Validate and sync; run a paired production profile if a clean GPU exists | CPU plus one GPU for inference | New run directory, exact manifests, paired quality and latency report |
| 14:45-15:45 | Diagnose remaining bottleneck; implement/test one further measured improvement if justified | CPU; optional short GPU validation | Measured refinement or documented negative result |
| 15:45-16:16 | Finish existing work, mirror artifacts, verify processes exited, update durable docs | CPU/read-only GPU checks | Final window status, evidence, remaining tasks |

These are intended allocations, not guarantees of available GPUs or positive results.
Independent CPU analysis can run during inference. Paired conditions run sequentially
on the same physical GPU to preserve comparison quality.

## Execution Rules

- Reuse heartbeat `georeuse-gpu-window-monitor`, every ten minutes, bounded to the window.
- Resume from `context.md` and this file; avoid repeating completed experiments.
- Local project: `/home/satyam/Documents/AI.703`. Remote writes only within
  `/rhome/satyam/projects/georeuse-vla`; repo is its `repo` subdirectory.
- Original specification is immutable; record changes in the working specification.
- Inventory the seven non-excluded hosts read-only before GPU use. `.66` access,
  including read-only inspection, was rejected by automatic review; do not retry it.
- Require a writable satyam host, no selected-GPU compute occupants, <=5% utilization,
  adequate free memory (RTX 3090 >=23000 MiB; A6000 >=37000 MiB), and CPU load
  <=75% of logical cores. Recheck immediately before launch and between cases.
- Never kill, stop, renice, restart, delete, or modify another user's work, including
  Michael and separate projects belonging to satyam.
- Route server test temporaries and caches into the project: `TMPDIR`,
  `PYTHONPYCACHEPREFIX`, unique pytest `--basetemp`, and pytest `cache_dir`.
  The first test run omitted basetemp; leave any default external temp files untouched.
- This window authorizes short inference/profiling/validation expected under one hour.
  Training and jobs expected over one hour remain outside this authorization.
- Use unique run directories; preserve all outcomes including failures and partial runs.
- Stop full-profile launches after 15:45 KST and tiny checks after 16:05; only launch
  when estimated completion fits the window. No new actions after the deadline,
  except reporting or necessary monitoring of already-started own work.
- Notify on launch, results, relevant blockers, and window completion. Quiet checks
  should avoid unnecessary notifications.

## Task State

1. Automation updated and active for this window.
2. Implemented removal of redundant KV index-select clones and shallow reads for the
   frozen selection summary. Server CPU equivalence tests: 37 passed, 5 subtests passed.
   Local CPU benchmark: 128-candidate conversion median 12.07 -> 0.90 us; synthetic
   field conversion only, not an end-to-end speedup. Import-order correction applied;
   final ruff, shell syntax, and all 12 production dry-run cases passed.
3. Cluster inventory: .80 GPUs 0/1/3 and .81 GPUs 1/3 empty; .79 CPU load above gate;
   .28/.62 CPU load above gate; .68 occupied; .82 connection reset. Review rejected
   even read-only .66 access because it is excluded. Do not retry that host.
4. First paired production validation launched at approximately 13:23 KST on .80
   GPU 0 after a fresh inventory (24101 MiB free, 0% utilization, no occupant,
   CPU load 9.44/36). Remote run root:
   `/rhome/satyam/projects/georeuse-vla/runs/stage1-paired-20261003-host80-gpu0-kv-copy-selection-opt`.
   Runner PID 2245753, status verified running and first episode started. Expected
   15-20 minutes. No completed quality/latency result yet. Do not modify runtime
   source or launch a duplicate while it runs; heartbeat follows this exact job.
5. On exit: mirror, validate the paired report, compare with +8.57 ms baseline,
   verify own runner exited and GPU released; preserve partial/unfavorable outcomes.
   Then continue remaining overhead diagnosis and measured optimizations.
6. First heartbeat check: cases 00-04 complete, all 4/4 (20/20 completed episodes);
   overall paired latency result remains pending.
7. Aligned overhead analysis completed on the earlier instrumented selection-opt
   run: 258 warmed queries, capture 3.8529 ms, geometry join 2.0411 ms,
   correspondence 0.8146 ms, summaries 0.3501 ms; staged moves on 24/258 queries.
   Artifacts: `analysis/stage1_paired_overhead_breakdown_20261003.md/json`.
   Candidate next experiment: verify raw observation RGB/depth equivalence versus
   forced observation refresh before changing capture to use the policy's raw
   observation. No runtime edits during the current profile.
8. Paired profile completed and validated: official 24/24, GeoReuse 24/24;
   production warmed means 213.96 / 220.40 ms, matched overhead +6.49 ms versus
   prior +8.57 ms. All six source hashes verified; own runner exited and GPU released.
9. Freshness probe completed in 14.30 s on .80 GPU 0: all 192 RGB/depth camera
   records differed between step-returned and refreshed observations. Candidate
   substitution rejected; retain fresh capture. Negative result mirrored and
   explained in `analysis/stage1_observation_refresh_probe_20261003.md`.
10. Next: benchmark/equivalence-check scalar finite checks in geometry plan helpers;
    then paired validate only if CPU checks pass and a clean window remains.
11. Scalar finite-check optimisation implemented. All 64 reference plans matched;
    45 server tests passed, lint passed. Full-join CPU medians at 128 candidates:
    local 393.93 -> 181.36 us; server 954.09 -> 467.34 us. Component-level evidence.
12. New active paired production validation on .80 GPU 0 at approximately 13:50:
    `stage1-paired-20261003-host80-gpu0-scalar-finite-opt`, runner PID 2276950.
    Expected 15-20 minutes; fresh GPU/CPU gates passed. Monitor this exact run first,
    keep runtime fixed, mirror/report all outcomes, compare to preceding +6.49 ms.
13. Independent CPU calibration diagnosis completed while that profile runs:
    36 exact-equivalence configurations, server ruff passed. Two-camera medians
    53.336 / 37.260 / 21.474 us for current / recomposed full / required-only.
    Candidate deprioritized because savings are only 0.016-0.032 ms. Runtime
    unchanged; next inspect duplicated target-filter/KV-staging passes, preserving
    sorting, move ordering and wrist-risk fallback. Explanation and raw data saved.
14. Scalar-finite paired profile completed: official 24/24, GeoReuse 24/24,
    warmed means 211.04 / 215.99 ms; matched overhead +4.67 ms. All 12 cases /
    48 episodes validated; six source hashes verified; exit 0 and GPU released.
    Full mirror/report saved. Still no speedup; sequential improvements descriptive.
15. Single-pass filtering/staging candidate passed 576 equivalence configurations
    locally/remotely and lint. At 128 candidates server 181.863 -> 139.923 us,
    local 56.726 -> 41.795 us. Runtime integration deferred due to modest component
    savings and changed timing bucket meaning. Next diagnose capture/correspondence
    costs without removing fresh observations or weakening geometry/risk semantics.
16. CPU component profiler identified depth conversion and pose validation costs.
    Implemented private-buffer conversion with same pinned float64 formula/order,
    bounds checks and untouched sensor storage. 54 pinned-helper cases and five
    invalid cases matched; 70 focused tests, lint, py_compile and dry-run passed.
    Complete two-camera capture CPU median 836.786 -> 732.914 us; no rendering
    included. Small 128x128 float64 regression preserved. Runner records seventh hash.
17. Active production paired run on .80 GPU 0, approximately 14:21 KST:
    `stage1-paired-20261003-host80-gpu0-private-depth-buffer`, PID 2314657.
    Expected 15-20 minutes. Fresh seven-host inventory and immediate idle guard
    passed (24101 MiB free/0%/no occupants, CPU 0.88/36). Freeze sources; monitor
    exact run, mirror/report, compare to +4.67 ms, verify seven hashes and GPU release.
18. Independent CPU pose-validation candidate completed: 458 configurations match
    acceptance, error messages and numeric values locally/server; 224 accepted,
    server ruff passed. Constructor medians local 18.436 -> 6.513 us; server
    66.914 -> 18.444 us. Same pinned finite-reference tolerances/checks. No runtime
    integration while profile runs. After completion consider broader core tests
    plus extreme finite/read-only/strided cases; add types source hash if changed.
19. Completed depth-buffer production paired profile: official24/24,GeoReuse24/24;
    warmed210.86/214.38ms, matched overhead+3.52ms. All12cases/48episodes validated,
    sevenhashes verified,exit0,GPUreleased. Full mirror/report saved; still no speedup.
20. Pose validation integrated after that verification.472referencecases match,
    232accepted; full CPU suite162tests+53subtests passed,lint/compile/dryrun passed.
    Legacy tests contained via tmp_path. Complete paired CPU capture735.862->580.690us,
    constructor63.920->17.364us. Component evidence only; runner records eighthhash.
21. Active .80GPU0 production comparison launched14:41KST:
    `stage1-paired-20261003-host80-gpu0-se3-finite-validation`,PID2339027,expected15-20min.
    Fresh seven-host inventory/idle guard passed,GPU024101free/0%/nooccupants,CPU0.29/36.
    Freeze runtime; monitor/mirror/report, compare+3.52ms, verify eight hashes and release.
22. Independent progress report and visually verified production plot saved:
    `analysis/stage1_optimization_progress_20261003.md/json/png`. Six completed
    profiles, trace modes separated, descriptive seed intervals/source hashes retained.
    Analyzer 7 tests and lint passed; no experiments repeated or active sources changed.
    Pending SE3 result excluded; latest verified overhead remains +3.52 ms.
23. SE3 finite-validation profile COMPLETE, exit0, ended14:56:23KST. All12cases/
    48episodes validated; official24/24, GeoReuse24/24, warmed211.40/214.45ms,
    matched overhead+3.314ms versus preceding+3.521ms. Small sequential difference
    not causal evidence; still no speedup. All eight hashes verified before further
    edits, runner2339027 exited, GPU0 released35MiBused/24101free/0%, no occupants.
    Full mirror/report saved; seven-profile progress plot updated/visually checked.
    No active GPU job. Next CPU diagnosis of remaining correspondence/application
    costs, avoiding completed probes; working spec1.67, original unchanged.
24. CPU-only risk-summary candidate:256decision-equivalence configurations matched
    locally/server;4focused tests and ruff passed. Server128candidate primary
    21.946->5.662us,wrist24.427->7.900us; only~0.033ms per pair. Defer integration
    and extra rollout. All8runtimehashes unchanged; no activeGPUjob. Raw evidence
    analysis/stage1_risk_summary_cpu_20261003.md/json. Next verify model/KV shapes
    and consider tiny application-path GPU component diagnosis after fresh inventory,
    not repeating completed rollout conditions. Working spec1.68,original unchanged.
25. Tiny synthetic KV GPU component probe complete in5.24s, .80GPU0,PID2379338,
    stage1-kv-component-20261003-host80-gpu0-1520. Fresh7host inventory/idleguard
    passed;302.5MiBcache,verified32layerBF16shape(1,32,605,128),start2. FourGPU
    snapshotchecks,2CPUtests,ruff passed. Nonempty fullapplication1.058-1.250ms,
    copy-only0.869-1.023ms,indexcreation0.069-0.080ms,synchronized diagnostic wall
    times. Events includehostgaps,scopesoverlap,nofullqueryattribution. Mirror/report
    saved,PIDexited,GPUreleased,all8productionhashes unchanged. Working spec1.69.
    Next tiny CPU+CUDA profiler capture if clean/deadlinefit, no duplicated rollouts.
26. CPU+CUDA profiler capture completed4.23s,.80GPU0,PID2385881exited/GPUreleased,
    stage1-kv-profiler-20261003-host80-gpu0-1528. Fresh7hostinventory/guards passed,
    3x48moves,302.5MiBcache.120kernels/call,421/420/420us summed device durations,
    all360CUDAcorrelations matched,6HtoDcopies. CPU ranges profiler-inflated,not
    productionlatency. Trace/result mirrored,2CPUtests/ruff,all8runtimehashes match.
    Report analysis/stage1_kv_profiler_20261003.md. Next isolated library compiled
    copy-loop candidate only if testable/measurable; no stale-pointer graphs/fusion.
    Working spec1.70,original unchanged;actual overhead remains+3.314ms.
27. Isolated TorchScript candidate complete4.22s,.80GPU0,PID2396257exited/released;
    stage1-kv-scripted-copy-20261003-host80-gpu0-1539. Fresh7hostinventory/guards,
    48CPU+48GPU exactsnapshotcases,ruff pass.31pairedsamples:1/8/48moves save
    0.082/0.075/0.073ms copyonly;0regresses0.021ms,128nomajorbenefit. Defer
    integration/extra rollout;raw regressions preserved,report/mirror saved.
    All8runtimehashes unchanged. Full serverCPU suite176tests+53subtests passes,
    CUDAoff/thread1/offline/containedtempcache. Working spec1.71,original unchanged.
    Next evidence/provenance consolidation and offline existing-summary reuse
    analysis if useful;no repeatedrollouts/microbenchmarks. Deadline16:16:22KST.
28. CPU-only offline reuse audit completed. Latest SE3 episode masks average
    official/GeoReuse32.129%/30.630% primary and33.471%/31.100% wrist; not FLOPs,
    geometry-only hit rates or independent quality evidence. All12cases revalidated.
29. NEW pinned baseline protocol issue verified with unmodified run_episode AST
    and fake dependencies: prev_images holds current images, not cache-epoch images.
    Three queries0/8/16,6currentmatches,4/4cachedstream mismatches. Local/server JSON
    identical except sourcepath;3focused tests/ruff pass. No simulator/model-pixel
    experiment or runtime change. Keep all faithful upstream evidence. NEXT separate
    actual model-input epoch trace, then corrected temporal control tested for
    resets/chunks/bothcameras before matchedquality/latency comparisons. Report
    analysis/stage1_temporal_reuse_audit_20261003.md. Working spec1.72,original
    unchanged; no activeGPUjob. This finding is protocol correctness,not novelty.
30. Final server CPU regression179tests+53subtests passed in3.16s;CUDAoff,
    threads1/offline/containedtemp/cache. All8productionhashes unchanged and
    recorded runners2339027/2379338/2385881/2396257 absent. Original SHA unchanged.
31. Prepared consolidated bounded-window handoff at16:01KST:
    analysis/stage1_three_hour_window_handoff_20261003.md. No active jobs;
    remaining window is final evidence/status only, no experiments to repeat.
32. Execution closeout verified16:13KST: all8runtimehashes/originalSHA unchanged,
    recorded runners absent, .80GPU0 still35MiBused/24101free/0%, host reports no
    compute occupants. No further experiment/runtime edit; handoff mirrored.
    Authorization ends16:16:22KST and must not be carried into subsequent work.
