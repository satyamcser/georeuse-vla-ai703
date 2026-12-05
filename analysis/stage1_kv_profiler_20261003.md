# KV Copy CPU And CUDA Profiler

3 October 2026, approximately15:27KST. Analysis-only capture; production unchanged.

## Completed Capture

Fresh read-only inventory of seven permitted hosts selected `.80`GPU0:
24101MiBfree,0%utilization,no compute occupants,CPUload0.38/36cores. `.66`
excluded. Immediate idle and foreign-process guards passed before profiling.
Synthetic BF16 cache302.5MiB,32layers,shape(1,32,605,128),startlayer2; no model
or training. Three48-move calls captured after five warmup calls and synchronization.
Previously completed snapshot/move-count benchmarks were not repeated.

Run `stage1-kv-profiler-20261003-host80-gpu0-1528` completed in4.23s. PID2385881
exited; GPU0 returned35MiBused/24101free/0%,no compute occupants. Two focused CPU
regression tests and ruff passed. All eight production source hashes reverified.
Chrome trace and source-hashed JSON mirrored locally; no other process modified.

## Unique Device Events

Parse only Chrome `cat=kernel, ph=X` events, not both operator aggregates and
kernel rows from `key_averages`, which would double-count device work. Associate
kernels to CPU launch events using CUDA correlation IDs, then locate those launch
events inside the three CPU annotations. All360kernel correlations matched.
Do not subtract CPU and GPU timestamps: their clocks need not align precisely.

| Call | CPU Annotation Duration us | Kernel Launches | Sum Of Unique Kernel Durations us |
|---:|---:|---:|---:|
| 1 | 17715 | 120 | 421 |
| 2 | 7783 | 120 | 420 |
| 3 | 7539 | 120 | 420 |

Total360kernel launches and6host-to-device copies. Each call gathers keys and
values and copies them into targets on30layers, yielding120launches. Aggregate
unique kernel duration1261us across three calls, approximately0.420ms per call.
Durations are profiler-reported microseconds with finite resolution, not a
measurement of uninstrumented production get_action latency.

Profiler CPU annotation durations are MUCH larger than the earlier isolated
uninstrumented component wall median1.059ms at48moves. Instrumentation overhead
is substantial; do not derive a production CPU/GPU percentage from this table.
Nested CPU ranges, CUDA API aggregates and operator/device summaries overlap.

## Next Decision

The evidence supports investigating host-side dispatch and per-layer allocation,
not treating the prior1.04ms CUDA stream interval as pure kernel execution. A
library-supported compiled copy loop, evaluated as an isolated candidate first,
could test Python-dispatch savings without changing index/copy semantics. It would
still launch the same kernels and must retain snapshots for cyclic/repeated sources,
exact BF16 values, layer boundaries and noncontiguous storage. Dynamic cache
lifetimes and malformed-layer behavior need explicit tests before integration.

No candidate is integrated yet. Do not adopt CUDA graphs with stale cache pointers
or build an unvalidated fused transport path within the remaining bounded window.
Only proceed if a scoped candidate has measurable benefit and preserves contracts;
otherwise consolidate results and hand off the justified next step. Further GPU
checks require another fresh inventory and deadline/occupancy guards.

Latest actual rollout remains official24/24,GeoReuse24/24,matched overhead+3.314ms.
These profiler results do not establish rollout speedup or explain that overhead
causally. Full original research scope and mandatory fresh observations unchanged.

## Evidence

- `artifacts/remote/stage1-kv-profiler-20261003-host80-gpu0-1528/result.json`
- `artifacts/remote/stage1-kv-profiler-20261003-host80-gpu0-1528/application_trace.json`
- Trace SHA256: `6fdaef83d02dcfb644a6b170ad6a8affcbd7b3bf9e36dd9a5bfc890b1cc63c27`
- `analysis/stage1_kv_profiler_inventory_20261003_1528.txt`
- `analysis/stage1_kv_application_gpu_20261003.md`
