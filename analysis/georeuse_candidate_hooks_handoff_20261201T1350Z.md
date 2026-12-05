# GeoReuse hook ownership and private-entry check, 1 December 2026

The latest owned GPU job remains the initialization witness on .80. Launcher
PID 1770788 and witness PID 1770800 exited with status 0 and released the GPU
under `/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
All seven files in its local mirror verified again. No remote, GPU or model
job ran during this wake.

## Verified CPU work

- The opt-in candidate timing entry tracks the exact renderer, temporal and
  geometry action chain, selection, video and inline prediction bindings.
  The common timer checks ownership outside the measured action interval.
  Cleanup closes the timing wrapper first and restores only bindings the
  candidate still owns. Whole-slot and in-place changes both invalidate
  evidence, and cleanup preserves those changes while restoring other slots.
  A partial initialization failure retains the original exception.
- The evaluator previously installed the inline predictor before setup logging.
  That would change the initialized root seen by `PrivateSetup.sources()`.
  The scoped path now performs the private pre-query read before installing
  inline transport, and restores the original predictor before the private
  post-query read. The CPU fixture verified one original initializer, one
  fake loader call, two reads of the original initialized objects, and
  eight calls through the timed rollout. This is fixture evidence, with
  fake frames and weights. A separate CPU `torch.nn.Module` probe confirmed
  restoration of the exact inherited predictor after one call.
- 142 unittest cases and 35 pytest cases passed. The latest saved-input
  replay still matches the geometry implementation hash
  `f90b1199db1620d8d43f6964136823492c4dc85fb3724a926cac8554bd2fbf5d`.
  Geometry and two-kernel KV performance results were unchanged.

## Local changes

- `baselines/vla_cache/run_libero_subset_eval.py`,
  `baselines/vla_cache/run_libero_baseline_timing.py` and
  `baselines/vla_cache/run_libero_private_baseline.py`.
- `georeuse/experiments/baseline_query_timing.py` and
  `georeuse/experiments/temporal_frame_protocol.py`.
- Focused regressions in `tests/test_baseline_timing_entry.py` and
  `tests/test_baseline_private_entry.py`.

## Remaining work

The ledger remains 5 PASS and 3 UNKNOWN and matched inference is still gated.
The October launcher and historical proof pins are unchanged. The newer
programmatic private entry supports the scoped candidate only by explicit
opt-in. A dated engineering launch connection still needs to bind the exact
candidate-installed action and selection exports to independently pinned
original Python references, verify the live hook and file effects, and
bind the measured phase budget and three matched cases before results.
The private checkpoint from the live witness is spent. The latest
end-to-end comparison remains GeoReuse +2.39 ms/query with 24/24 successes
per arm. There is no formal Stage 1 acceptance contract.
