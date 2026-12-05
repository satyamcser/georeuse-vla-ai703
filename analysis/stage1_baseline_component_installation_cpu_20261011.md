# Component Installation CPU Control

Completed 11 October 2026, 06:57 KST; working implementation 1.123.
The six-hour authorization still ends 07:22 KST; no implicit renewal.

## Measured Result

Eight new controls; 291 selected CPU tests pass locally in 1.706s and on the
original remote environment in 12.004s. Explicit Ruff lint/format passes for
17 files. Initial local controls passed, but the remote draft failed one test
because Torch 2.2 has only _register_load_state_dict_pre_hook, not the newer
public API used in the fixture. The fixture was corrected to the pinned API;
raw failed checks, lint/format records and both source drafts are retained.
No production API, loader or runtime was changed to accommodate the test.

A single distinct CPU installation control completed in 5.637500s, exit0,
threads1/offline/contained caches, CUDA hidden and uninitialized. Predeclared
scope: two component classes, dimensions llm4096/action7/proprio8, exact saved
reference digests, strict loading and zero missing/extra keys. Expected bound
90s, timeout150s, started before 07:02 tiny cutoff; no inference/GPU launch.
Available CPU memory before launch was 108,340,028 KiB, above the 4GiB gate.
This is not a main-checkpoint staging or full-workload duration measurement.

| Component | Matched Installed Entries | Installed BF16 Bytes | Missing/Extra Keys |
| --- | ---: | ---: | --- |
| L1 action head | 16/16 | 302,235,662 | 0/0 |
| Proprio projector | 4/4 | 33,636,352 | 0/0 |

Both planned components completed. These counts are tensor entries, not policy
samples or separate trials. The FP32 proprio checkpoint is copied into an
already-BF16 module; all four resulting byte hashes match the separately saved
CPU BF16-cast references from 1.122. All 16 action entries likewise match.
No tolerance, statistical test, quality threshold or benchmark tuning was used.

## Actual Execution And Boundaries

Exact pinned L1/MLPResNet/Proprio class definitions are compiled as private AST
modules. Ordinary actual Torch CPU constructors run at source-derived dimensions,
then .to(BF16).eval(), torch.load(..., map_location='cpu', weights_only=True),
one module. prefix removal and original strict Module.load_state_dict copying.
Installed state is checked against the PREVIOUS independently saved reference
record, whose content hash is bound before construction. Constructor dimensions
also come from the pinned previous source-derived contract, not observed shapes.
No forward or predict_action method is invoked.

This explicitly skips upstream module import/setup and original production
initialize/get_action/component loader wrappers. There is no actual VLA,
processor, tokenizer, image input, simulator, cache or action association.
AST subset execution is NOT full actual-backend/import/loader validation.
map_location='cpu' is confined to this owned CPU control and does not repair
or alter the production loader. GPU installation/copy conversion remains unknown.

The two trusted input files total 369,517,930 bytes. Full hashes are checked
before loading and after installed-state comparison on the same descriptor;
before/after path/descriptor identities are checked. Standard ZipFile guards
reject JIT dispatch before trusted loading. Original source/checkpoint files
are read-only; no tensor payloads are copied to local or evidence directories.
An owned CPU RNG fork restores constructor randomness, and comparison preserves
Python/Torch RNG and parameter versions in controls. Private modules are released
between components; the isolated CPU process exited normally. No other process,
foreign hook or production tensor/counter/config was modified.

Seventeen selected actual source/image pins total 552,512 bytes and match prior
immutable local snapshots, checked before imports/construction and after copying.
Includes Torch loader/module/linear/normalization sources, component sources and
the CPython shim. This is selected file identity, NOT complete Python/native/
transitive libtorch or mapped-memory provenance. Source associations are saved;
existing snapshots were reused without overwriting them. All 216 previous
delivery hashes match locally/remotely before documentation; protected files
and all prior helpers remain unchanged.

## Controls

Actual tiny Torch FP32-to-BF16 copying matches independent byte references.
Comparison preserves reference data/RNG/parameter versions. Changed installed
bytes, wrong shape/dtype/cast digest, missing/extra/empty reference denominators,
overridden state reader and foreign state hooks fail closed before callbacks.
Actual tiny checkpoint installation leaves the file unchanged. Foreign loader
hooks reject before file/hook access and remain owned by their caller.
These are CPU controls only; they do not validate private full-policy setup.

## Decision

Passed: exact CPU component installation against saved references, scoped
constructor/name/shape/dtype/digest denominators and selected-source/file checks.
Still unknown/open: full model shard payloads/installed policy weights/live
checkpoint consumption, actual production initialization/provider/tokenizer/native
state, guarded GPU CLI, independent 15.94GB staging/storage/hash/full-workload
duration fit, matched live modes/broader coverage and formal reference/tolerance/
statistical acceptance. No full-policy, GPU parity or Stage 1 flag is promoted.

Original Stage 1 is NOT certified complete. Existing corrected production
result remains +2.39249ms overhead, no speedup. No neural safety, FLOPs reduction,
quality parity, novelty, policy repair or expanded reuse intervention claim.
No active own CPU/GPU/test/SSH job. Full launch cutoff passed; no further model
launch is justified through open gates. Finish the exact window handoff, then
stop at 07:22 KST and delete the heartbeat without renewal.

Raw records: analysis/stage1_baseline_component_installation*_20261011.json.
Drafts: artifacts/remote/baseline_component_installation*_preformat_20261011.
Next: connect independently declared checkpoint references to the actual private
full-policy setup and runtime/launcher gates, then bounded matched live validation.
