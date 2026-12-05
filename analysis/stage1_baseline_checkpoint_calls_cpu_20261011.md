# Baseline Loader Call Association CPU Contract

11 October2026,02:28 KST; working1.117. Window remains01:22-07:22 KST.

## Implemented

New baseline_checkpoint_calls.py installs explicit-boolean opt-in wrappers only
on declared module/class Python loader endpoints. DefaultFalse/None inspects
nothing. Actual original functions and helper source files are pinned before
installation; duplicate endpoints, unsupported descriptors, unknown arguments,
malformed sources, unauthorized roots and path/count schemas reject first.
Supported module functions, normal methods, classmethods, staticmethods and
inherited descriptors retain original binding/dispatch. Future callers supply
independent canonical path/count requirements; these are not derived from calls.

Each original invocation happens exactly once with unchanged args/kwargs and
returns the exact original object or raises the exact original exception.
Diagnostic path failures invalidate evidence without replacing original results.
Nested/reentrant calls retain original order. Records contain role, canonical
path, completion/error and count, never tensors or returned weight dictionaries.
Explicit per-path min/max bounds, complete role coverage, original callable/code
identity, source hashes and owned hooks are checked by validate(). Missing,
excess, changed, incomplete or failed calls latch invalidity.

Maximum256 roles/256 paths per role/64 calls per path and4096 stored events.
After budget exhaustion original calls still run; observed/unrecorded totals
are retained and evidence becomes invalid. Error strings are bounded to256;
total error count is retained. Private summary copies cannot mutate evidence.
Owned rollback/close restore local descriptors or remove inherited shadows,
preserving foreign replacement/deletion. Active close rejects. Closed aliases
delegate to originals; retained owner/binding references are released on close.
Cleanup tries other owned hooks after a restoration failure, reports invalidity
and raises that original cleanup error. A blocked restoration may leave a
closed delegating wrapper; cleanup is not falsely reported successful.

**This observes loader argument/completion/count associations only.** It is not
a filesystem permission guard, file-read/weight-byte attestation or proof that
weights were installed in the returned model. In particular, a path mismatch
does not suppress an original loader invocation. Private cfg/path/write checks
must pass before any model setup; future entry must reject invalid evidence
before query hooks/inference. All checkpoint-consumption/loaded-weight-state/
full-backend/Stage1 certification flags remain false. Passing validate() alone
must never authorize inference. No production entry connection is implemented.

## Actual Source Inspection And Controls

Read-only source snapshots preserved four current original-environment files,
362267bytes total:transformers/modeling_utils.py,models/auto/auto_factory.py,
models/auto/processing_auto.py andsafetensors/torch.py. No package imports or
model execution occurred in this source inspection. Independent current hashes:
- modeling_utils:69b79e56cce5493cd8f474c4a0a5c27a7d1b650a554b4abd48a3e5cf72db0b86
- auto_factory:c017394b364a5750b1c91dd1ce8712f55af89021c2a8cd17053aad8698e781bd
- processing_auto:67f728935888241f73f202c92604edbcd574206801a6d6039f1cb7765f8548b2
- safetensors/torch:f3f476d1f8c04fe65fa3797426556a0b7afa43f8c4db9db6b799c7cf84748f3d

Current cache_utils/Llama source hashes match the existing recorded decoder
runtime. Current transformers/__init__.py declares4.47.0; do not assume the
dynamic model's4.40.1 expectation is the actual runtime version. This is a
current-source observation, not a new model-import/version compatibility test.
Native safetensors/Torch binary bindings are still unvalidated.

25new tests;189selected combined CPU tests local1.235s/remoteoriginalCPU5.000s,
Ruff lint/format pass. Eleven source/config hashes checked before/after; earlier
capture/graph, immutable spec, production evaluator/profiler andrepo config are
unchanged. Exact source-pinned AST controls exercise the actual HF safetensors
load branch, upstream get_processor andload_component_state_dict with FAKE
backends. Loader/processor argument order, trust_remote_code,weights_only and
original DDP prefix removal/object associations are preserved. These are NOT
real shard reads, Torch weight loads, model initialization or backend validation.

Controls include no-op/opt-in, descriptor/source/path/count schemas, identity,
original errors/RNG/calls, nested/keyword/Path arguments, missing/excess calls,
bounded recording with explicit adverse denominators, same-file code changes,
ownership, partial-install rollback, cleanup failure, closed aliases and owner
release. Initial17-test mock/staticmethod rollback fixtures failed and are
preserved; fixtures corrected without relaxing unsupported-callable checks.
Initial remote188tests passed while lint/format failed; all negatives and
intermediate passing records remain separate from the final189-test pair.

Final helper SHA df547ed07deb6b0132e52380de16909923a5f883ff3f13198e095b79db01d999;
test SHA168a1a3a7ebf2c0ee92886fcc00dd8b0afea7c53baaf9b8d741d2544efbfc0c1.
Rawrecords:stage1_baseline_checkpoint_calls_*_20261011.json. Latest passing
pair:validated_final_checks andvalidated_final_remote_checks. Source snapshots
and current lineage in stage1_baseline_loader_{sources,runtime_lineage,
source_archive}_20261011.json; source archive under artifacts/remote/
baseline_loader_sources_20261011. Historical decoder archive is unchanged.

## Next And Status

Next actual required-runtime-role provider, private-copy/postsetup/cfg binding
and CPU integration of captures/loader associations into the separate entry.
Then fail-closed GPU launcher/native-loaded pins, storage/copy/hash and whole-job
duration fit; distinct matched live validation only after all gates pass.
No real private checkpoint copy, GPU/VLA/renderer/rollout/training launched.
All own test/SSH sessions exited; no own active job. Protected upstream remains
unchanged. FormalStage1/reference/tolerance/statistical acceptance/broader
coverage still open. No intervention/safety/FLOPs/parity/speedup certification;
measured production result remains+2.39249ms overhead, no speedup. Full06:42,
tiny07:02, deadline07:22 KST; no implicit renewal.
