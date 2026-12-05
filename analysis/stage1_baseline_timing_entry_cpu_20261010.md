# Separate Baseline Entry CPU Integration

10 October2026,21:54KST. Working1.110. No GPU/model/renderer/rollout/training
launched. Authorized window ends11October01:19:33KST, unchanged.

## Completed Integration

`baselines/vla_cache/run_libero_baseline_timing.py` connects the separate opt-in
observer and strict saved-trace validator around the existing subset entry.
Disabled calls invoke the original runner without inspecting upstream objects,
installing hooks or creating diagnostic files. Direct script invocation refuses
execution: this integration deliberately provides NO GPU launch CLI.

Enabled calls require a new contained evidence root, a predeclared faithful
full-inference/cache case, independent state-vector fingerprints, content-pinned
initial-state file roles and complete checkpoint file coverage. Source pins for
the entry/setup/runtime reader are checked before its setup hook. Expected query
and runtime source files are also checked. Additional diagnostic traces, GeoReuse
interventions, videos, quantization, wrong condition/task/trial/seed options and
unsafe run-id/log paths reject before model setup or evidence-root creation.

The existing runner initializes the model first. Its logging-setup call then
checks the actual configuration and supplied loaded-runtime source reader,
before installing query timing. It does not add a state-loader call, render,
reset, model forward, configuration repair or RNG operation. Original logging
return values are returned unchanged. Only owned hooks are restored; foreign
changes are preserved and invalidate the entry's evidence.

Case/source/state/input manifests, raw queries, loaded-runtime pins, evaluator
logs/summary and independent entry status are stored in the unique root.
Completed traces must pass exact episode/state/query/warmup validation and join
the evaluator's mode/task/trial/seed/outcome totals, success rate and log identity.
Unknown/failed trace evidence is not silently omitted. No trace report is accepted
from a completed policy run merely because its runner returned0.

The callable preserves the original runner result. Callers MUST inspect
entry-status.evidence_valid in addition to the runner return/exit before accepting
evidence. A future guarded CLI must exit nonzero on evidence-invalid status.
Status-persistence failure after successful evaluation raises; if the evaluator
already raised, its original exception identity takes precedence. Disk failure
may leave no independent status file, so its absence must always reject evidence.
Initialization failure, runtime/query pin mismatch and action exceptions retain
partial artifacts and independently record failure when storage permits.

## CPU Verification

Twenty new tests and60 prior cases pass:80 combined locally in0.225s and remotely
in1.088s. Ruff check/format and local syntax checks pass for both new files.
Remote tests use CUDA hidden, threads1/offline and project-local temp/caches.

Tests execute the ACTUAL subset-entry main function and SHA-verified pinned
upstream run_task AST, with FAKE model, action/episode functions, task suite,
initial-state files and checkpoint. This is not an actual simulator/model run.
They verify both modes/two tasks/two episodes; post-model attachment; original
RNG/action/counter/argument behavior; entry/query/runtime pin rejection; complete
checkpoint and state-file pins; containment/no-overwrite; diagnostics exclusion;
summary mismatch; synchronization failure; foreign/deleted hook ownership; model
setup and action exception identity; logging-path mutation before writes; and
independent status-persistence failure behavior.

The initial recursive summary-mismatch test fixture error is retained in
`stage1_baseline_timing_entry_initial_20261010.json`; the fixture now modifies
only dictionaries containing a seed. Lint's first record passes and is retained
in `stage1_baseline_timing_entry_lint_initial_20261010.json`. Combined verification
and source hashes are in `stage1_baseline_timing_entry_checks_20261010.json`.

Protected original specification, production profiler, subset evaluator,
observer and validator remain unchanged. The subset evaluator still matches its
1710 launch pin `7e9840be720985d64ce2b231d71522158e4ca88735474a514cf1cdccb491cf06`.

## Exact Remaining Gates

NEXT CPU/read-only work: discover and preserve REAL checkpoint/state-file/vector
manifests and actual loaded-source provider contracts, then bound duration from
existing evidence. The fake runtime reader/file-role fixture does NOT prove real
checkpoint selection, actual dataset-loader file association, device binding or
actual loaded model/backend compatibility. Input file hashes alone do not prove
that an evaluator consumed those files. That actual binding remains a gate.

No executable launcher, device inventory/idle guard, production loaded-runtime
reader or duration validation was added in this pass. Implement/test those only
after useful CPU preflight work; do not treat the callable as launch approval.
Formal reference/tolerance/statistical adequacy remain unresolved. The300-record
coverage proposal remains nonlaunchable and non-certifying. Any job expected
over1hour requires new approval; never split a longer job merely to evade that
limit. Current deadline/launch cutoffs still apply to any later authorized run.

Requested decoder closure stays complete; formal original Stage1 acceptance
stays open. Expanded intervention remains unsupported. Latest corrected
production remains +2.39249ms overhead, no speedup. No neural safety, quality
parity, FLOPs reduction, novelty or full-project completion is claimed.
