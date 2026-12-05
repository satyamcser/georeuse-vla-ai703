# Baseline Real Input And Loader Audit

10 October 2026,22:15KST. Read-only input inspection and contained CPU tests.
No model, live task suite, simulator, renderer, policy, rollout or GPU was loaded.
Original specification, pinned upstream and production entry/profiler unchanged.

## Verified Inputs

`stage1_baseline_real_inputs_20261010.json` records the complete checkpoint tree:
268 files,15,950,806,966 bytes (14.855GiB), streaming SHA-256 in78.84seconds.
This includes192 historical backups,51 download-cache files and25 other files;
none was deleted, rewritten or copied as model weights. Paths must resolve inside
the authorized project; aliases, changed file sizes/metadata and tree membership
changes fail closed. These are individually stable file snapshots, not an atomic
filesystem snapshot or proof that a future loader consumes those bytes.

Checkpoint path remains the original pinned OpenVLA-OFT directory:
`/rhome/satyam/projects/georeuse-vla/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/checkpoints/openvla-7b-oft-finetuned-libero-spatial`.
All four weight shards, action/proprio heads, LoRA adapter, configs, tokenizers,
processor files and source files are included, with no model-weight allocation.

The project-contained `.libero/config.yaml`, five actual loader/task/path source
files and all ten Spatial BDDL/state-file roles are pinned. Literal source
inspection confirms default task order0-9 without importing LIBERO. Each actual
state file contains50 vectors of92 float64 elements. Indices0-4 are individually
fingerprinted:50 distinct task/state-index pairs, not150 independent states
after three seed repeats. This does not establish statistical adequacy.

The restricted reader permits only the NumPy reconstruction/dtype/array and
codec globals used by these trusted project assets, rejects other globals,
storage references, unexpected members, trailing data, oversized archives,
nonfinite/nonfloating matrices and duplicate selected vectors. It is not a
general-purpose sandbox for arbitrary untrusted pickle data.

`stage1_baseline_state_loader_control_pinned_20261010.json` compares these assets
against the exact pinned `Benchmark.get_task_init_states` method AST and original
Torch2.2.0/NumPy1.26.4 file loader on CUDA-hidden CPU. All500 available vectors
match shape/dtype/bytes, and all50 selected fingerprints match. Actual library
sources are verified before the control; files remain byte-identical afterward,
CUDA is not initialized. Task/path roles are supplied from the pinned manifest:
this is not actual suite factory/config resolution or model/renderer validation.
The initial control with retrospective library pins is preserved separately;
the explicit pre-probe pin control supersedes it for that narrower claim.

## Loader Write Contract

Actual `openvla_utils.py` SHA-256 is
`0ee61ce0eb79f9a661ec4a99454878d8842cc0d6d62fb00c4b2ba5de4573631c`.
Its local-checkpoint branch calls `update_auto_map` and
`check_model_logic_mismatch` before `from_pretrained`.

- `update_auto_map` unconditionally adds a timestamped config backup and writes
  the config with the prescribed `auto_map`. Even an already canonical config
  is opened for writing and another backup is created; byte change is conditional.
- Source sync searches `./prismatic/`, so working directory is part of the
  contract. Missing/different modeling or configuration sources are copied into
  the checkpoint, with backups on mismatch; identical source bytes are untouched.
- LIBERO import can create its config outside the project if configuration
  containment is omitted. The existing project-contained config was only read.

Three exact-source AST CPU tests exercise config rewriting/backups, identical
source no-write, and mismatched source copy/backup on temporary FAKE files only.
The real checkpoint and upstream files were not changed to make a gate pass.

The separate timing entry currently pins inputs before model initialization,
and checks an independent actual-runtime provider after setup. Those preflight
pins cannot alone certify post-setup file consumption. A future launcher needs
an explicit write/loaded-source contract, such as disposable run-local copies of
mutable metadata/source files plus pinned read-only weight references, with
before/after validation. This strategy is not yet implemented or validated;
do not hardlink mutable files or silently disable upstream loader behavior.
No live runtime-source provider or guarded GPU launch CLI exists yet.

## Duration Evidence

`stage1_baseline_duration_evidence_20261010.json` preserves hashes and12 printed
episode durations from the existing four pilot runs. Repeated progress-display
lines are explicitly removed in pairs, not counted as extra episodes. The
successful task0-2/index0 durations range7.00-11.43seconds, mean8.7267seconds.
Linear300-episode illustrations are35.00-57.15minutes, mean43.63minutes, BEFORE
six setup/teardown phases. They omit seven tasks, indices1-4, unsuccessful/max-step
episodes, future contention and complete synchronized query scope.

The pinned Spatial evaluator caps policy steps at220; an eight-action chunk has
nominal28 queries at that ceiling. This is not a wall-clock bound. There is no
validated expected whole-plan duration or proof of completion within one hour.
No launch was justified by the optimistic pilot illustration. Jobs expected
over one hour still need new approval; do not split jobs to evade that limit.

## Verification And Decision

Twenty new audit/loader tests and82 selected combined baseline tests pass:
local0.248seconds,original remote CPU1.261seconds. Ruff check/format pass.
Initial NumPy-version fixture mismatch, lint/syntax mistakes, remote archive-path
failure and oversized local SSH argument failure are retained in distinct JSONs.
The successful real input audit is not rerun merely to erase negative records.

The real input-identification gap is closed. Live loaded-provider/write
containment, guarded launcher, duration fit, broader matched baseline coverage
and a predeclared reference/tolerance/statistical contract remain open.
Decoder closure stays complete; original Stage1 acceptance is not certified.
No intervention, neural safety, quality parity, FLOPs reduction or speedup claim.
Latest corrected production overhead remains+2.39249ms. No active own job remains.
Deadline01:19:33KST/full00:39:33/tiny00:59:33 remains unchanged.
