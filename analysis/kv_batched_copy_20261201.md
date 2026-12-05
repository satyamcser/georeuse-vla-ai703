# Batched GeoReuse KV copy feasibility

The prototype replaces four indexed operations per active layer with a two-kernel
gather and scatter across all active layers. At 30 active layers that replaces
the 120 indexed kernel dispatches observed in the earlier copy profile with two
copy kernel dispatches. The prototype still pays for the pointer table, indices,
scratch allocation, and both kernel launches.

The gather writes a separate snapshot before any destination is updated. This
preserves cyclic moves and repeated sources by design. The prototype supports
batch-one dense FP32 and BF16 caches with uniform contiguous or token-major
strides and checks the active tensors for shared storage before launch.

## Checked on 1 December 2026

- 24 offline CUDA builds passed across SM75, SM80, and SM86, both layouts,
  both word sizes, and gather/scatter specializations. The JSON records the
  probe hash and every compiled binary hash.
- 12 existing PyTorch KV transport and probe regression tests passed on CPU.
  Those tests cover the reference path. The new kernels still need the 48
  standalone GPU comparisons against the reference, followed by synchronized
  timings for 1, 8, 48, and 128 moves.
- Lab preflight found no suitable GPU. The idle A6000 devices on host .62
  were on a host with load 102.22 on 64 cores. The local RTX 2080 Ti also
  reported an active compute process. GPU parity, copy timing, and VLA
  rollouts each have zero attempts for this prototype.

## End-to-end budget

In one earlier instrumented profile, 24 of 258 warmed queries staged moves.
A separate older component probe measured about 1.06 ms for 48 moves. If
both values held in the current production run, eliminating the entire copy
would save around 0.10 ms averaged over queries. This calculation assumes
those measurements transfer across configurations. The historical production
gap was 2.39 ms, so the active-copy path alone is unlikely to close it.
Measure the per-query geometry preparation path next to find costs that apply
even on queries without moves.

The prototype is isolated under analysis. Stage 1 remains uncertified.

- [Prototype](kv_batched_copy_probe.py)
- [Compile matrix](../runs/kv-batched-copy-20261201/compile-matrix.json)
- [Historical copy profile](stage1_kv_application_gpu_20261003.md)
- [Historical paired baseline](stage1_paired_cache_epoch_production_20261003_report.md)
