# GeoReuse geometry and GPU KV handoff

## Fixed-camera replay

The isolated source-projection memo reuses a token only when its sampled
source depth is bit-identical and camera pose and intrinsics match. It always
rechecks visibility against current target depth and uses dense projection
when pose changes or inputs are outside scope. No runtime path was enabled.

Across nine consecutive saved dual-camera pairs, the memo matched exact
correspondence bytes, selected masks, risk decisions and KV moves. It also
passed ten boundary and invalidation cases, including half-pixel rounding,
depth near the occlusion threshold, moving-camera fallback, and mutation of
returned data. It reused 1,768 of 2,304 valid primary-camera projections.
The corrected paired CPU comparison used identical timing instrumentation
and measured a median saving of 0.0151 ms/query (21 pairs after 12 warmup pairs).
The initial timing with an instrumentation asymmetry remains preserved.
57 focused regression tests passed. Keep the memo isolated given the small gain.

- `analysis/geometry_fixed_camera_memo_probe.py`
- `runs/geometry-fixed-camera-memo-20261201/paired-equal-timing.json`
  SHA-256 `c483a26b0e3a04538a0c3569f3f26f3a1f4d2c5dacfad62a1fe152720f032cdf`

## Lab GPU copy probe

Host .79, physical RTX 3090 GPU 1, UUID
`GPU-deeec37c-8494-7b4c-9262-8583507ecf89`. First immediate load 24.31/36
and second 25.77/36. Both had 24,237 MiB free and 0% GPU use before launch.
Before both attempts the seven permitted hosts were inventoried, and the
launcher checked selected-GPU occupancy. No inference or model initialization
occurred. The active GeoReuse rollout still uses the PyTorch copy.

1. `/rhome/satyam/projects/georeuse-vla/runs/kv-batched-copy-gpu-20261201T0940Z`,
   PID 757365, exit 1. Lab Triton 2.2.0 rejected an indirect constexpr type
   passed into the pointer constructor. Full stderr and partial result retained.
2. `/rhome/satyam/projects/georeuse-vla/runs/kv-batched-copy-gpu-20261201T0940Z-v2`,
   PID 1335965, exit 0. The equivalent literal pointer types compiled.
   PyTorch 2.2.0+cu121, Triton 2.2.0. Passed all 48 bit-exact GPU checks
   for FP32/BF16, contiguous/token-major layouts, no-op/single/cyclic/
   repeated-source moves, multiple tiles, and untouched layers.

Both PIDs were absent and the selected device returned to 24,237 MiB free,
0% utilization, no compute occupants. Local mirrors for both runs under
`artifacts/remote/` match the remote hashes file for file. Final timing
JSON SHA-256 `b4af51b2603ba197e7459368bbed467679e8cf733042db5c60a82da30b74c8a5`.
The updated probe also compiled all 24 offline CUDA variants.

Synthetic cache shape (1, 32, 605, 128), 32 BF16 layers, start layer 2.
Synchronized wall time includes staging, allocation, and CPU dispatch.
Each move count used 30 measured alternating-order pairs after 10 warmup pairs.

| Moves | PyTorch median ms | Batched median ms | Median paired saving ms |
| --- | ---: | ---: | ---: |
| 1 | 1.635 | 0.748 | 0.869 |
| 8 | 1.362 | 0.508 | 0.823 |
| 48 | 1.244 | 0.519 | 0.737 |
| 128 | 1.461 | 0.743 | 0.683 |

The bit-exact cases used smaller tensors with specified layouts. The timing
workload used representative buffer sizes but did not measure policy latency,
real cache-layout coverage, or task quality. The observed component savings
apply to nonempty transport calls only.

## Resume here

Do not repeat either successful component benchmark unchanged. The critical
path is the live Stage 1 readiness check. The October 26 declaration has
41 runtime sources and 54 expected full-policy sources, but its checkpoint
points to the previously mutated October 19 copy, its host/device and
deadline are old, and its GPU-launch flag is false. It is a source reference
only. Before spending storage on a new copy, independently verify the v6
source and generated-class requirements against present project files and
prove how the untouched upstream config backup is to be recorded under the
file-effects gate. Rebase a fresh preparation/reference only after those
checks and shared-filesystem capacity verification. Preserve prior writes.
The latest Stage 1 witness remains .68 PID 2922864, exited with evidence
rejected. Zero new initialization and matched-inference attempts.

After an admissible live witness, audit the actual cache layouts and
transport frequency before considering opt-in batched copies. Preserve
the default fallback for unsupported, aliased, or mixed layouts. Keep
the engineering summary separate from formal certification and from the
unresolved authoritative statistical and acceptance contract.
