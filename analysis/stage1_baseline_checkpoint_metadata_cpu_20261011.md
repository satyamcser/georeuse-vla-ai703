# Checkpoint Header Association CPU Evidence

Completed 11 October 2026, 06:33 KST; working implementation 1.121.
Window still ends 07:22 KST, no implicit renewal.

## Result

Six new metadata association controls pass; 274 selected CPU tests pass locally
in 2.280s and on the original server environment in 12.110s. Explicit Ruff lint/
format passes. Two new files only; production/upstream/prior helpers untouched.
All 176 previous delivery hashes match locally/remotely before documentation.

One distinct actual CPU metadata observation passes in 0.413s, exit0. Independent
model.safetensors.index.json hash matches the saved checkpoint copy manifest.
All 982 indexed tensor entries match the four original model-shard headers with
no missing/extra/duplicate/misassigned tensor or shard. All recorded dtypes BF16.
By exact recorded first-name prefix: language_model 291, projector 6,
vision_backbone 685. These counts are not full-policy or independent samples.

Actual pinned safetensors Rust safe_open validates the format; only keys and
get_slice(...).get_shape() are requested. JSON header names/shapes agree with
the native reader; dtype strings are taken from the native-validated headers.
No get_tensor call, tensor payload request, Torch import or model initialization.
CUDA explicitly hidden, thread/cache paths contained. No GPU inventory or launch
was needed for this bounded data-only CPU work.

## Contract And Preservation

Pure controls cover complete copied associations, input non-mutation, missing/
extra/duplicate/wrong-shard denominators, missing indexed tensors, path escapes,
unsupported names/shape types/ranks/dtypes and duplicate JSON keys. Actual
inputs additionally check path/type/size/symlink containment, bounded headers,
index content hash, before/after shard/index identities and library hash pins.

Four explicitly read prefix headers total 126,464 bytes; index is 94,764 bytes.
Seven exclusive snapshots total 1,444,438 bytes: four raw prefix headers, index,
safetensors __init__.py and _safetensors_rust.abi3.so. Rust image is 1,223,000
bytes, SHA-256 e6f17a9e9846bc2bc4ad94cc5431746b59785de3d2681ef2666e8890ae192dfb.
Source/image content pins are checked before and after native metadata calls;
actual raw export/module-file association is checked before calling safe_open.
Snapshot hashes match the actual observation. Preformat drafts also retained.
No checkpoint tensor payloads were copied to local or remote evidence roots.

## Exact Limits

Historical full shard hashes are recorded but NOT rehashed in this observation.
Prefix hashes and stable file metadata do not establish current tensor payload
contents, atomic filesystem protection, installed-model state or byte consumption.
Native mmap/OS read-ahead behavior and total physical IO were not measured.
No mapped/transitive-library/backend implementation proof is claimed.

Separate action_head--150000_checkpoint.pt and proprio_projector--150000_checkpoint.pt
files, LoRA adapter and other active assets are explicitly excluded, not silently
counted as consumed. Complete exclusion names are in the raw metadata record.
The CPU reader does not connect actual tensor installation to the live provider.
No actual private 15.94GB copy, GPU CLI, VLA initialization or matched live run.

All installed-weight, checkpoint-consumption, GPU-authorization and Stage 1 flags
remain false. Full provider/tokenizer/native-state associations, private staging/
storage-hash-duration fit, guarded live validation and formal reference/tolerance/
statistical/broader coverage gates remain open. Passing header controls alone
does not justify a GPU launch or certify baseline acceptance.

Latest production result remains +2.39249ms overhead, no speedup. No neural
safety, FLOPs reduction, quality parity, novelty or expanded reuse intervention.
No active own job. Full cutoff 06:42, tiny cutoff 07:02, deadline 07:22 KST.

Raw records: analysis/stage1_baseline_checkpoint_metadata_*_20261011.json.
Snapshots: artifacts/remote/baseline_checkpoint_metadata_*_20261011.
Next handoff must preserve these exclusions and not infer consumption from them.
