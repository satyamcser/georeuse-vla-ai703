# KV Application GPU Diagnosis

3 October 2026, approximately 15:20 KST. Completed synthetic component probe;
no model, training or production source changes.

## Shape And Safety

Pinned checkpoint configuration plus installed `LlamaConfig` resolves to 32 decoder
layers, 32 KV heads, hidden size4096 and head dimension128, BF16. Configuration
SHA256: `bcb688a66f3e94a42311b77d37b7e1484886701f7b2aa8e36d165dfccac92ae6`.
Synthetic batch size1 and sequence length605 follow the single-episode setup and
an earlier actual KV trace, which recorded 30 applied layers starting at layer2.
This is representative of that trace, not a guarantee for every production query.

Fresh read-only seven-host inventory selected `.80` GPU0:24101MiBfree,0%utilization,
no compute occupants, CPUload0.60/36cores. `.66` excluded; `.82` connection reset;
`.68/.28/.62` occupied or CPU-constrained, including Michael's resident `.62` jobs.
Those processes were not modified. `.81` and `.79` also had empty eligible GPUs.

The probe repeated the immediate idle check before GPU initialization, checked for
foreign selected-GPU compute PIDs before each move-count case, and had a16:05KST
cutoff. It uses only our project run/cache/temp directories. Total synthetic KV
storage302.5MiB. Process2379338 completed in approximately5.24s and exited; GPU0
returned35MiBused/24101free/0%, no compute occupants. All eight production source
hashes reverified unchanged. An occupancy snapshot cannot guarantee exclusivity
between checks; there was no observed foreign compute occupant during this probe.

## Measurements

21 alternating-order samples per scope after five warmup calls. Wall timings
include CUDA event recording and final synchronization; synchronized no-op is
retained as instrumentation reference, not silently subtracted. CUDA event stream
intervals include host enqueue gaps and must not be called pure kernel execution.

| Moves | Full Runtime Wall ms | Copy-Only Wall ms | Two Index Tensors Wall ms | No-op Wall ms |
|---:|---:|---:|---:|---:|
| 0 | 0.047 | 0.039 | 0.069 | 0.037 |
| 1 | 1.250 | 1.023 | 0.076 | 0.025 |
| 8 | 1.058 | 0.869 | 0.069 | 0.021 |
| 32 | 1.074 | 0.872 | 0.070 | 0.021 |
| 48 | 1.059 | 0.899 | 0.077 | 0.021 |
| 128 | 1.093 | 0.973 | 0.080 | 0.020 |

Copy-only scope uses prebuilt indices and excludes runtime validation, bookkeeping
and index creation. It is a diagnostic scope, NOT a production replacement.
Scopes overlap; their medians/differences must not be summed or treated as exact
causal decomposition. For zero moves the production function does not create
indices; the separately timed tensor-creation scope is hypothetical in that row.

## Equivalence And Interpretation

Four GPU snapshot checks matched exact expected results for cyclic swaps, repeated
sources, untouched early layers and full untouched slots; BF16/FP32 and strided
storage covered. The same four cases passed in CPU tests. Two focused tests and
ruff passed, including a guard that excludes only our PID and other GPU UUIDs.

Non-empty transport has measurable standalone cost; index allocation alone is
smaller than the copy path. Thirty layers require 120 indexed copy/gather calls,
so host enqueue and per-layer dispatch are plausible targets, NOT proven dominant
kernel costs. A short CPU+CUDA profiler capture can distinguish those costs before
choosing a library-supported optimization. No runtime optimization integrated yet.

Earlier instrumented rollout staged moves on only24/258 warmed queries. That is
from another runtime/trace condition and is not necessarily the exact application
frequency here. Do not multiply that rate into this synthetic timing and claim a
measured contribution to the latest+3.314ms full-query overhead. Fresh-capture cost,
correspondence, risk policy, token quality and inference remain separate concerns.
No new rollout result or speedup claim is made; original research scope unchanged.

## Evidence

- `artifacts/remote/stage1-kv-component-20261003-host80-gpu0-1520/result.json`
- `analysis/stage1_kv_application_gpu_probe.py`
- `tests/test_kv_application_probe.py`
- `analysis/stage1_kv_component_inventory_20261003_1517.txt`
- `artifacts/remote/stage1-georeuse-kv-transport-pruning-layer/with-georeuse-kv-transport-pruning-layer-tasks-0-trials-1-seed-7-20260930/vla_cache_kv_transport_trace.jsonl`
