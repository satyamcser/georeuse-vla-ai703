# Baseline Runtime Graph CPU Contract

11 October 2026,02:14 KST; working1.116. Authorized window still ends07:22 KST.

## Verified Progress

Added baseline_runtime_graph.py, a separate explicit-boolean opt-in witness.
Default False/None returns before inspecting arguments. It installs no hooks,
imports no model/backend library, and executes no model/processor/library method.
The caller supplies actual objects, raw attachment paths, explicit config paths
and loaded Python library callables. No filenames/classes are guessed from a
historical capture. Revalidation is required before a future caller uses it.

The witness traverses ordinary raw registered _modules dictionaries, recording
ordered children, optional None slots and shared-module aliases. It pins actual
classes/MRO and forward/predict_action/call/get_intermediate_layers callables,
including supported Python wrappers, bound methods and partials. Source files
are streamed once per unique path per snapshot, rather than once per module.
Private object/code identities detect equal-class replacement and same-file
method changes; replaced module dictionaries or attachment/config owner chains
also reject. Partial/closure non-callable metadata is bounded and witnessed.

Explicit metadata preserves scalar and container types, finite float hex values
(including signed zero), dict keys, tuple/list/set distinctions. It never invokes
foreign serializers or tensor string conversion. Shared limits:4096 metadata
nodes,2MiB string/key bytes,32 nesting levels,65536-character strings/keys,
256-bit integers; module graph maximum10000 entries and128 nesting levels.
Ordinary native instance-dictionary descriptors are accepted; properties and
unknown descriptors/mappings/callables reject without invoking them. Cyclic
graphs, missing fields, unaccounted local module hooks and compiled callables
reject. Revalidation failure latches invalid; restoring a changed field cannot
make the same witness valid again. Original source-read exceptions propagate.
close() releases retained objects; summaries are private metadata copies.

## Controls

21 new tests;164 selected combined tests pass locally in1.162s and in the
original remote CPU environment in4.464s. Remote repository Ruff lint/format
checks pass. Nine source/config hashes match before and after checks, including
the immutable spec, production evaluator/profiler and unchanged1.115 capture.
No production or pinned upstream edits; only two new files were formatted.

Tests cover opt-in/no-op, ordered nested/aliased modules, optional slots,
deduplicated streaming, object/method/code/config/attachment/library changes,
wrapper data, properties, cycles, budgets, unknowns, local hooks/compilation,
scalar-type/float distinctions, latched invalidity, source-read error identity,
private summary copies and reference release. A small CPU PyTorch Sequential
(Linear/ReLU) is inspected without forward execution; its parameters and RNG
are unchanged by observation. Local PyTorch2.11 and remote2.2 exercise the
actual registered-module representation, NOT the VLA checkpoint/backend.
Unsupported native torch.nn.functional.linear callables deliberately reject;
they are not silently labeled Python-source validated.

Initial17-test fixtures failed because SimpleNamespace uses a native member
dictionary descriptor and a replacement code object had incompatible free
variables. These negatives are preserved. A remote162-test run passed while
lint/format failed; that record is retained separately. Formatting and further
scalar/hook/wrapper controls produced distinct validated164-test records.

Final source hashes:
- helper:bfeafbe6b137cd225a3ba02f2807bf46fc08f14b256d3bc3a0c46f1071d083b0
- tests:4f18e21aaf54aa936638c359f771847e3164967a18193e2712ce2d776a407aff

Raw records are analysis/stage1_baseline_runtime_graph_*_20261011.json.
Latest passing pair:validated_final_checks andvalidated_final_remote_checks.
Initial, intermediate passing and unfavorable fixture/lint/format data remain.

## Limits And Next Gate

**This is registered Python graph and explicit-field provenance only.**
It is not yet connected to initialize_model or the separate baseline entry.
Required production roles, actual config/processor/tokenizer/attention/cache
bindings and native-library/binary provenance are not yet supplied/validated.
Function-global dependencies/global module hooks, unselected config fields,
arbitrary nonregistered objects, tensor state and earlier hostile in-memory
changes are not certified. Source hashes do not prove loaded bytecode or weight
consumption. No model tensors/caches are inspected or modified by this helper.
All checkpoint-consumption/full-backend/Stage1 certification flags remain false.
Passing validate() alone must never authorize inference.

Next: CPU-tested actual runtime role resolver/provider and private-checkpoint
loader-argument/consumption/postsetup binding; connect to the separate opt-in
entry with owned cleanup. Then separate fail-closed launcher, storage/copy and
complete-workload duration fit; distinct live matched validation only if all
gates pass. No real15.94GB private copy, GPU/VLA inference/rollout/renderer or
training was launched. All own test/SSH sessions exited; no own active job.

Formal original Stage1 remains open: reference/tolerance/statistical acceptance
and broader matched baseline coverage are unresolved. No post-hoc threshold,
intervention, neural safety, FLOPs reduction, quality parity or speedup claim.
Latest measured production overhead remains+2.39249ms, not speedup. Full launch
cutoff06:42 KST, tiny07:02 KST, deadline07:22 KST; no implicit renewal.
