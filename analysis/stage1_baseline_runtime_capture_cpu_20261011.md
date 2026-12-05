# Baseline Initialization Capture CPU Contract

11 October2026,01:56KST; working1.115, renewal ends07:22:00KST.

## Implemented Scope

New diagnostic baseline_runtime_capture.py observes only the existing
initialize_model call. Explicit boolean opt-in; defaultFalse/None returns
before inspection. Independent initialization/helper source pins checked
before installing its owned wrapper. Original initializer is called once per
original invocation, returns the same tuple/components, and preserves original
exceptions. Diagnostic failure invalidates capture without replacing setup
results. sources() must pass before any query hook or inference is permitted
by a future caller; invalid/absent/repeated/closed captures reject.

Strong private original component/config references remain until close. Root
classes and actual forward/predict_action/call descriptors are source-pinned
without invoking them. Python wrapper chains, callable closure cells and
partial-bound methods are inspected, including the actual pinned vision
unpack_tuple(partial(bound_method,...)) convention. Cycles, unsupported
callables/descriptors and empty closure cells reject. Root callable/code
identity and source bytes are rechecked; same-file method replacement or
original code reassignment rejects. No descriptor/property/model method is
executed by provenance inspection. No model imports, tensor copies or hooks
on model forward/action/cache were added.

Only the owned initializer hook is restored. Foreign replacement/deletion is
preserved, installation failure rolls back an owned partial assignment, active
and reentrant close reject, closed aliases delegate directly to the original.
Close releases retained component/config/binding references. Private summaries
and returned source maps cannot mutate controller records.

**This is returned-component-root provenance, not a full backend provider.**
No global dependency closure, nested registered modules, library/binary backend,
processor internals, checkpoint consumption or loaded configuration is yet
certified. Partial keywords and non-callable closure data are not numerical
configuration pins. A source-file digest is not proof that arbitrary in-memory
code matches disk; private identity checks detect subsequent observed changes,
not hostile modification before capture. Runtime freeze and independent actual
source/config/consumption contracts remain mandatory. It is not connected to
the live baseline entry or a GPU launcher. All formal certification flags remain
false. Passing sources() alone is insufficient to authorize inference.

## Tests And Pins

26new tests;143selected combined CPU tests local0.467s/remoteoriginalenvironment
4.701s pass, repository Ruff check/format pass. CUDA hidden/threads1/offline;
remote caches/temp paths contained. Seven code/config hashes verified before
tests and unchanged afterward. No active own test/SSH/GPU job remains.

Controls cover no-op/opt-in/source rejection, original tuple/config/RNG/call
identity, exceptions, missing/wrong components, repetition, source-reader error,
before-initialization access, duplicate installation, ownership/close/rollback,
strong-reference release, reentrancy, same-file method/code changes, unknown
descriptors and cyclic callable graphs. Exact source-pinned AST controls execute
the original initializer with FAKEcomponents in original model/proprio/head/
processor/unnorm order and preserve its original cfg.unnorm_key mutation.
The exact loaded unpack_tuple wrapper is inspected with a fake featurizer whose
method raises if called. Neither control imports or runs a real model.

Original initializer source SHA
b265b241a608138ce09a4426312fe6eb32a6327af2c1b45377677c6723ec1cf8;
actual loaded modeling source SHA
58011d78a27a1b44a8729052b5fd8e06c4dec79fe531e3c91ef91538ccdc1e3a.
Local controls use preserved source files; remote controls check the exact
actual upstream/cache files against those hashes before AST use. Source content
is not retroactively assigned to new model execution; none occurred here.

Observer SHA65d7d9d37d209367f0ea777c10f8382d242b13118b0642bc63c5e13016e9e104;
test SHA2e935f1fb80fbe827d985e7bdc304269f2ea7177e3c9bf540df8ba761f9ac3d0.
Original specification/upstream/production evaluator/profiler and1.114 entry/
streaming helper remain unchanged. Only two new files were formatted.

Initial19test fixture failure (callable TestCase captured in a closure) is
retained; fixture changed without weakening unknown-callable rejection. Initial
remote143tests passed but import/loop-binding/style/format failed; those records
are retained separately from validated results. Raw records:
stage1_baseline_runtime_capture_initial_checks_20261011.json,
stage1_baseline_runtime_capture_combined_checks_20261011.json,
stage1_baseline_runtime_capture_remote_checks_20261011.json,
stage1_baseline_runtime_capture_validated_remote_checks_20261011.json and
stage1_baseline_runtime_capture_final_checks_20261011.json.

## Next Required Work

Extend actual runtime provenance to nested registered module/callable graph,
processor/config/library/attention/cache/backend sources and independent
architecture/config/path roles. Then verify actual private-checkpoint loader
argument/consumption and predicted postsetup file effects; connect to the
separate entry with owned failure cleanup/noninterference CPU controls. Keep
source/config pins independent, never use a callback returning guessed paths
as a full backend proof. Only afterward validate guarded launcher, storage/
duration fit and a distinct small matched live validation.

No GPU/model/renderer/rollout/training/private-weight-copy or cleanup occurred.
Stage1 formal reference/tolerance/statistical gate remains open. Decoder closure
is already complete; no repeats. No intervention, neural safety, parity, FLOPs,
novelty or speedup claim. Latest measured production+2.39249ms overhead unchanged.
