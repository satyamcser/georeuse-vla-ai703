# Cache Provenance Three-Hour Work Plan

Authorized renewal: 3 October 2026,19:40:56-22:40:56 KST
(10:40:56-13:40:56 UTC). Same safety rules as the previous window;
short GPU inference/diagnostics under one hour only, no training.

## Schedule

| Time KST | Work | Resource | Evidence |
|---|---|---|---|
| 19:40-20:25 | Implement observation-only per-layer slot ledger and transactional contracts | CPU | Reset, alias reconstruction, partial writes, append/crop, cyclic transport, failure tests |
| 20:25-21:15 | Connect opt-in diagnostic hooks to the pinned cache/decoder path; verify with actual CPU cache | CPU, then clean GPU if available | Exact write positions, source epochs, loaded-library hashes, noninterference checks |
| 21:15-22:10 | Short real cache-epoch shadow trace and offline freshness analysis | Clean GPU inference and CPU analysis | Per-layer age/unknown/copy counts and geometry-reference compatibility, not latency |
| 22:10-22:40 | Assess supported cache-boundary shadow measurements, preserve artifacts and final handoff | CPU; tiny checks before22:30 only | Evidence-based next boundary protocol; no speculative intervention |

These are allocations, not promises of positive results. Prior profiles and
microprobes are complete; do not repeat them merely to fill time. The original
full research scope remains unchanged; speedup remains outstanding.

## Contracts

- No production policy or default instrumentation changes. The ledger observes
  metadata only; it must never write cache tensors, select tokens or alter actions.
- Per-layer source computation age and original camera/frame/position metadata
  survive reuse, reconstruction and snapshot-based copies. Geometry must address
  the original source frame, not assume the immediately previous query.
- Reconstruction update calls with OLD states are not decoder computations.
  Actual forwarded/write positions override guessed pruning schedules.
- Unknown aliases, unsupported writes and partially failed queries must mark
  provenance unknown; no assumed rollback or blanket freshness assignment.
- Keep faithful baseline and opt-in cache-epoch controls separate. Instrumented
  traces are not production latency evidence or neural safety validation.
- Pin actual loaded model/cache/decoder sources in new diagnostic manifests.
  Current library hashes cannot retroactively establish old run environments.

## Safety and Automation

- Local writes only `/home/satyam/Documents/AI.703`; remote writes only
  `/rhome/satyam/projects/georeuse-vla` (repo subdirectory `repo`).
- Never modify another user's processes or any other project, including Michael
  and separate satyam projects. Exclude .66 from all access.
- Before each GPU launch, read-only inventory of seven hosts with explicit SSH
  key; writable satyam host, no selected-GPU compute occupants,<=5% utilization,
  >=23000MiB free RTX3090 or>=37000MiB free A6000,CPUload<=75%cores.
  Immediate occupancy guard and between-condition checks remain mandatory.
- Unique run roots; freeze shared remote runtime during jobs; mirror all results,
  including partial/unfavorable ones; verify source pins and own process exit.
- CPU tests: CUDA hidden, threads1, offline, project-contained temp/cache/pytest
  paths. Do not touch legacy external temporary files.
- Full diagnostic/profile launches stop22:10, tiny checks22:30. Every launch must
  fit before22:40:56. At expiry stop new work and summarize; no implicit renewal.
- Renew the existing heartbeat every10minutes until13:40:56UTC. Notify meaningful
  launches, results, blockers and expiry; otherwise DONT_NOTIFY.

## State

1. Authorization and plan recorded; prior final handoff reviewed. No own active
   GPU job. Implementing pure metadata ledger before model hook integration.
2. Pure ledger and15focused tests COMPLETE19:58KST; server15+9subtests/ruffpassed.
   Six-stage actual patchedCPUcache audit passed90knownslotkey/value comparisons,
   reconstruction aliases/cycles/append/crop/failure tested. Raw/report mirrored.
   No GPU/modelhooks yet. Next opt-in pinned context instrumentation and real
   write-position/alias proof; production unchanged, no repeat of completed audit.
3. FinalCPU regression232tests+62subtests passed3.95s;newfilesruffpass,immutable
   originalSHA reverified. No runningGPU/test/session. Pureledger andaudit source
   hashes match rawJSON. Modelhook integration is NEXT,not already installed.
4. Scoped cache/decoder observer CPU implementation COMPLETE20:13KST,11actual
   CPUcache tests,full243tests+62subtests passed4.97s/ruff. No evaluator connection
   or realLlama/GPU yet. Next explicit trace/controller/visionepoch mapping with
   loadedsourcepins/defaultdisabled/output tests; then safelyguarded shadowrun.
5. Trace-only controller/evaluator integration complete20:34KST;7newtests and
   instrumented-profile rejection guard pass;full250+62subtests5.27s/ruff/syntax/
   dryrun/originalSHApass. Loadedcache/decoder pins,BOS AST,32layers/2images/
   256patch contract checked before hooks. RGB-only refs not 3D evidence.
   Fresh7hostinventory .81GPU1empty24121free/0%,CPU1.26/36. Preparingunique
   stage1-cache-slot-shadow-20261003-host81-gpu1-2036,not yet launched. Immediate
   guard still required; expectedfewminutes,official task0seed7/noGeo copies.
6. Real slot diagnostic2036 COMPLETE20:37KST,51seconds,success1/1,exit0;
   21launchhashes/4loadedpins verified,runner2927433 exited/GPU1released.
   10queries,320decoderwrites/10oldreconstructions,no unknowns. Reused visual
   slot/layer/query observations47938,ofwhich32752age>1 (68.32%);maxage9queries.
   RepeatedobservationsNOTunique tokens/neural-safehits. FullCPU256+67subtests
   passed5.00s/ruff;finalvalidatedJSON/report saved. Next CPU-only same-run
   geometry source join to PRE-query ledger,not current post-query freshslots.
7. CPU-only PRE-query geometry/provenance join COMPLETE20:58KST;9focusedtests,
   full265tests+67subtests5.56s/ruff. Local/server reports equal exceptrootpath.
   Older than geometrysourceepoch:primary23698/44032,wrist5512/13568;outside
   selectedfootprint oldprimary1168/11712,wrist1690/4512. Repeated32layer/query
   observationsNOTneural safety/unique tokens/speedup. Next supportedpinned
   boundaryhook inspection and isolatedfreshreference CPUcontracts; only launch
   new diagnosticaftertests/freshinventory/timefit. No activeownGPUjob.
8. Fresh predecoder capture2111 COMPLETE21:10:54KST,53seconds,success1/1;
   all23launch/9loadedpins verified,runner3010866 exited/GPUreleased,mirror117.76MB.
   TenBF16vision/projector/pixel tensors verified;10action+RGBhashes equalprior2036.
   No extra modelforward/cache/config/RNGwrites;instrumentedtimingsrejected.
   CPUcropaudit confirms pinned0.9area center-crop absentfromfullcamera grid+
   rotation;max5.3883pxpatch-center shiftin224domain,NOTRGB/neuralerror evidence.
   FullCPU278+67subtests12.11s/ruffpassed. NEXT loadedimageprocessor inspection,
   testedexplicitpixelregistration;no repeatGPUcapture/no speculativepolicychange.
