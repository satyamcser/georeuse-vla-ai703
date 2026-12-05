# Compiled KV Copy Candidate

3 October 2026, approximately15:39KST. Analysis-only TorchScript candidate.

## Safety And Equivalence

Fresh read-only seven-host inventory selected `.80`GPU0:24101MiBfree,0%utilization,
no compute occupants,CPUload0.44/36cores. Immediate idle and foreign-PID guards
passed; `.66` excluded. No other process modified, no model or training loaded.

The candidate compiles the existing gather-then-copy loop with installed
`torch.jit.script`; it still issues indexed operations per layer. No CUDA graphs,
stale tensor pointers, fused kernels, thresholds or token ordering changes.
48 exact CPU and48 exact GPU snapshot cases passed: FP32/BF16, contiguous/strided,
empty/single/cyclic/repeated-source moves and start layers0/2/4. Expected results
come from original pre-mutation snapshots, including untouched slots/early layers.
These are valid-list copy-scope tests, NOT full malformed-cache contract coverage.

## Same-GPU Paired Component Results

Synthetic BF16 cache(1,32,605,128),32layers,start2,peak305.502MiB. Prebuilt indices;
compilation and30warmup calls excluded.31alternating-order sample pairs per move
count. Wall times include event recording and synchronization; CUDA stream event
intervals include host enqueue gaps, not pure kernel time.

| Moves | Eager Copy-Only Wall ms | Scripted Copy-Only Wall ms | Median Paired Change ms |
|---:|---:|---:|---:|
| 0 | 0.056765 | 0.077392 | +0.020834 |
| 1 | 0.887125 | 0.811041 | -0.082057 |
| 8 | 0.884154 | 0.816962 | -0.075191 |
| 48 | 0.884222 | 0.808231 | -0.072651 |
| 128 | 0.915082 | 0.917023 | +0.001041 |

All regressions preserved. Empty input is slower,128moves show no meaningful gain,
and1-48moves save only roughly0.07-0.08ms in this isolated scope. This excludes
runtime move validation, index setup, empty/malformed caches and full inference.
No rollout benefit, quality expansion or end-to-end speedup is inferred.

## Decision And Regression Check

Defer production integration and another paired rollout. The benefit is modest and
not uniform, while production integration would need broader exception/partial
mutation/layer validation coverage. The original zero-move fast path must remain
intact in any future integration. Preserve the candidate for later justified
systems work; do not use it to reduce the original research scope.

Unique run `stage1-kv-scripted-copy-20261003-host80-gpu0-1539` completed4.22s,
PID2396257exited, GPUreturned35MiBused/24101free/0%,no compute occupants. All
eight production hashes reverified unchanged. Candidate test and ruff passed.
Complete server CPU regression suite then passed **176tests plus53subtests**,
in3.47s test time, with CUDA disabled, threads1,offline HF mode and contained
project temp/cache paths. Local pytest is unavailable; tests ran in the existing
server environment, not via a new installation.

Latest actual paired profile remains official24/24,GeoReuse24/24,matched overhead
+3.314ms. No further runtime modification or new rollout was justified here.

## Evidence

- `analysis/stage1_kv_scripted_copy_candidate.py`
- `tests/test_kv_scripted_copy_candidate.py`
- `artifacts/remote/stage1-kv-scripted-copy-20261003-host80-gpu0-1539/result.json`
- `analysis/stage1_kv_scripted_inventory_20261003_1539.txt`
- Full regression invocation: remote `python -m pytest tests -q`, CUDA disabled,
  `--basetemp=/rhome/satyam/projects/georeuse-vla/tmp/pytest-full-20261003-1540`,
  `-o cache_dir=/rhome/satyam/projects/georeuse-vla/cache/pytest`.
