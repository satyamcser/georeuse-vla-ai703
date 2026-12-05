# Review-upgraded GeoReuse experiment protocol

Checked: 2026-11-30T07:58:17Z

## Purpose

This record applies the reviewer feedback to the experiment design without turning unavailable GPU work into a claimed result. The study is split into two evidence lanes:

1. **CPU/reproducibility lane:** source reconciliation, protocol validation, guard checks, and regression tests.
2. **GPU/task-quality lane:** same-GPU paired inference on a fixed checkpoint and fixed task/seed manifest.

The lanes are reported separately. A pass in the first lane does not imply task success, latency improvement, or Stage 1 certification.

## Review changes

- The primary comparison is now explicitly paired by task and seed, not a difference between unrelated aggregate means.
- The timing scope is end-to-end `get_action` latency after warm-up and synchronization; geometry, transport, validation, and synchronization overhead remain inside the GeoReuse path.
- The official condition is the no-GeoReuse intervention control. The GeoReuse condition is the dynamic wrist-risk mode. Full inference remains a separate baseline requirement and is not silently replaced by the VLA-Cache control.
- Each GPU case must pin the physical GPU UUID, checkpoint/source hashes, task order, seed, warm-up rule, trial count, and cache mode before execution.
- The runner must refuse to continue when CPU load exceeds 75% of actual cores, GPU utilization exceeds 5%, free memory is below the declared threshold, a compute occupant appears, or the physical UUID changes.
- The acceptance rule remains an open external requirement. No post-hoc tolerance or significance threshold is introduced here.

## Predeclared GPU matrix

| Condition | Cache mode | Role | Minimum denominator |
|---|---|---|---:|
| Full inference | `off` without VLA-Cache intervention | quality/timing baseline | 3 seeds × 4 tasks × 2 paired repeats |
| Official VLA-Cache | upstream cache control | closest published efficiency baseline | 3 seeds × 4 tasks × 2 paired repeats |
| GeoReuse dynamic wrist-risk | `kv-transport-inline-filter-dynamic-wrist-risk` | proposed method | 3 seeds × 4 tasks × 2 paired repeats |

The current runner has a validated official/GeoReuse paired profile. Full-inference must be added as a separately evidenced condition before a publication claim; it is not inferred from a cache-off label.

## Current measurements

- CPU review-validation command: `PYTHONPATH=. pytest -q -p no:cacheprovider --disable-warnings --maxfail=0` on the six source/protocol/GPU-selection test modules.
- CPU result: **39 passed, 64 subtests passed, 0 failed**, in 0.17 seconds on the local workstation.
- GPU/task result in this pass: **0/1 witness attempted; 0/1 completed; 0/0 inference calls; 0/0 get_action calls; 0/0 matched profiles**.
- The permitted-server inventory was read-only. `.81`, `.68`, and `.80` had occupied GPUs; `.28` was occupied; `.62` had no free memory; `.82` was unreachable; `.79` had one apparently free RTX 3090 (24,221 MiB free, 0% utilization) but CPU load was 30.87 on 36 cores (85.75%), above the 75% gate. No process was changed.
- The local workstation GPU driver was unavailable, so it was not used as an official witness.

## Evidence boundary

The preserved 30/30, 27/30, 27/30, and 30/30 task-success values remain prior recorded comparison results. They are not replaced by the CPU test result above and are not presented as a fresh GPU rerun. Stage 1 remains **NOT CERTIFIED** because the authoritative checkpoint, coverage, quality/timing aggregation, tolerance, and statistical acceptance contract is absent.

## Next admissible run

When a clean permitted GPU becomes available, run one fresh source/private-copy audit, then the three-condition paired matrix only if all engineering gates are positive. Report success, warmed end-to-end latency, p50/p95, reuse ratio, memory, gate overhead, adverse outcomes, and the exact denominator. If any gate fails, stop and preserve the negative evidence.

