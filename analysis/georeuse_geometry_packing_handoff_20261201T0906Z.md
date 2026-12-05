# GeoReuse geometry packing check

## Result

The isolated candidate used the archived robosuite observation collector and
removed the copies of ordinary numeric image arrays that would otherwise be
discarded when image concatenation is disabled. The original full observable
update, modality handling for other sensors, order, raw outputs, and public
return fields remained in the experiment. The candidate also retained the
original image packing when concatenation was enabled. The AST probe verifies
the archived collector hash before making its one local experimental edit.
No installed simulator, evaluator, or production path was patched.

Reference and candidate used the same ten verified saved dual-camera records
as deterministic input to archived robosuite sensor functions with a fake
renderer. Forty paired observation checks covered forced and ordinary reads,
concatenation on and off, and a reset midway through each replay. Exact output
keys, shape, dtype and bytes, camera call order, proprioception sensor count,
observable timers and sampling flags, and observation cache bytes all matched.
No live simulator or real rendering time was measured.

31 measured paired blocks per setting after 10 warmup blocks:

| Image concatenation | Median paired CPU change, ms/query |
| --- | ---: |
| Off, archived default | −0.0246 |
| On, unchanged packing branch | +0.0031 |

Keep the candidate isolated. A roughly 0.025 ms saving on a CPU stub does
not justify changing the simulator integration by itself.

- Probe: `analysis/geometry_observation_packing_probe.py`, SHA-256
  `40068188db8e3f7e10e65e308e8592a4d11ccb771921fdc9fdfb8a5d2c72f7d0`.
- Full timing samples: `runs/geometry-observation-packing-20261201/component.json`,
  SHA-256 `429fb17766b9a6066d649c40c942976254b84997dd0b8501e12fa3afc4d2374f`.
- Related regression suites: 54 passed, five archive-path-dependent tests
  skipped locally. The separate replay did load and execute the mirrored
  robosuite methods.

## Resume here

Do not repeat the packing or deferral timings unchanged. On nine consecutive
pairs of the verified prior dual-camera replay, the primary camera had
bit-identical intrinsics and pose in 9/9 pairs. The wrist had identical
intrinsics and pose jointly in 0/9. This is a useful eligibility diagnostic
for a primary-camera same-pose optimization. Evaluate it as a CPU shadow
first, keeping fresh source/target depth, visibility, token-grid conventions,
same-source/target mappings and collision behavior. Require identical reuse
masks, risk-routing decisions, and KV moves for saved cases and adversarial
cases near visibility and pixel boundaries. Preserve the dense reprojection
fallback when geometry is moving or the numerical result is ambiguous.
Avoid promoting sparse correspondence or wider reuse solely from geometry
counts, since wrist risk uses whole-stream statistics and the full neural
validation remains open.

Read-only lab inventory completed this wake. The idle 3090s on .79 had
CPU load 30.62 on 36 cores, above the limit of 27. All .62 cards had
compute occupants and its load was 115.31 on 64 cores. .28 was busy and
overloaded. .81, .68 and .80 had no eligible GPU, and .82 reset SSH.
No new owned GPU job, KV probe, policy initialization, or matched inference
started. Latest recorded Stage 1 witness remains .68 PID 2922864 (exited,
GPU released, evidence rejected). Formal certification remains pending.
