# Component Checkpoint CPU References

Completed 11 October 2026, 06:47 KST; working implementation 1.122.
Window ends 07:22 KST; no implicit renewal. No active own job.

## Result

Nine new controls; 283 selected CPU tests pass locally in 1.700s and on the
original remote environment in 11.639s. Explicit Ruff lint and format checks
pass for 15 files. Only a separate analysis entry and its tests were added;
production, upstream, evaluator/profiler and previous helpers remain unchanged.
All 196 previous delivery hashes match locally/remotely before documentation.

One distinct, bounded two-component CPU read completes in 7.434548s, exit0,
original Torch 2.2.0+cu121, threads1, offline, CUDA hidden and uninitialized.
Two files total 369,517,930 bytes. Their independent historical full content
hashes are now rechecked before deserialization and after reference generation.
The same open file descriptor is hashed/read/rehashed with before/after path
and descriptor identity checks. No 15.94GB staging, model initialization,
policy forward, cache action, GPU launch or rollout occurred.

| Component | Tensor Entries | Raw Dtype | Raw Tensor Bytes | Nonfinite Elements |
| --- | ---: | --- | ---: | ---: |
| action_head--150000_checkpoint.pt | 16 | BF16 | 302,235,662 | 0 |
| proprio_projector--150000_checkpoint.pt | 4 | FP32 | 67,272,704 | 0 |

These are checkpoint dictionary entry counts, not policy samples. No missing
component is silently dropped: both planned files completed. All 23 other
active checkpoint assets are explicitly excluded from this observation.

## Exact Reference Contract

The independent checkpoint-copy manifest hash is checked before selecting
inputs. Before importing Torch, four actual loader source/image files are
pinned; actual module-file and torch.load/export/code-file bindings are checked
before loading. Pins are checked again afterward. Four exclusive snapshots
total 189,284 bytes: torch/__init__.py, serialization.py,
_weights_only_unpickler.py and the _C CPython shim. These do NOT establish full
libtorch/native/transitive dependency or mapped-memory provenance.

Pinned upstream openvla_utils.py uses weights_only=True, strips one module.
prefix and casts action/proprio modules to BF16 before load_state_dict. This
offline reader adds map_location='cpu' only for its own checkpoint read; no
production loader is modified. Each entry records original and normalized
names, shape, raw dtype, contiguous byte SHA-256 and a separately declared CPU
BF16-cast SHA-256. DDP prefix collisions fail closed rather than silently
overwriting. All 16 BF16 action references retain identical raw/cast hashes.
The FP32 proprio references must NOT be equated with installed BF16 bytes.
Declared CPU casts are not evidence of GPU installation/copy conversion parity.

Before trusted Torch loading, standard ZipFile inspects bounded unique members,
stored compression, unencrypted format, metadata/expanded-byte budgets and
explicit state-dictionary entries. TorchScript constants/code members are
rejected before torch.load, because Torch 2.2 can dispatch JIT archives even
when weights_only=True. No ad hoc tensor/pickle decoder or model method is used.
This is a reader for already trusted, content-pinned project assets, NOT a
general untrusted-deserialization security sandbox or resource-isolation proof.

Only exact dense contiguous CPU floating tensors are accepted; individual and
total byte counts are bounded. Tensor hashing uses chunked byte memoryviews,
not multi-GB read_bytes allocations. CPU BF16 casts are private outputs; raw
tensor dtype, shape, pointer/version and Python/Torch RNG remain unchanged.
Raw nonfinite counts are recorded, not hidden or used as quality acceptance.

## Controls And Negatives

Controls cover raw/cast digests, source-name normalization/collisions, original
tensor/RNG noninterference, scalar/empty/BF16 hashes, unsupported tensor/layout/
dtype/device rejection, TorchScript/path/compression rejection, missing archive
metadata/expanded-budget bounds, actual tiny Torch save/load, pre-load hash/
size/symlink/escape rejection and after-load checkpoint mutation rejection.

Initial local draft: eight controls, one failure/one error because Torch 2.11
adds .format_version/.storage_alignment metadata. Explicit bounded allowances
were added after inspecting its actual standard archive; JIT remains rejected.
Initial lint/format failures and preformat sources are preserved. One rsync
separator error prevented retrieving formatted drafts and caused a subsequent
source-precheck rejection before remote tests. Correct paths and explicit
zip(strict=True) resolved these; failed runs are excluded, never backend proof.

## Open Gates

Main model shard payload hashes were NOT revalidated here; previous 982-entry
metadata result remains metadata-only. Installed policy weights, live loader
consumption, full VLA/processor/tokenizer/native state and full-source closure
remain unverified. No faithful-cache/full-inference association or timing/quality
comparison was run. No guarded GPU CLI, real independent private staging,
storage/hash/full-workload duration fit or expanded live coverage is validated.

All installed-weight, consumption, GPU-authorization and Stage 1 certification
flags remain false. Formal reference/tolerance/statistical acceptance is still
unresolved; no post-hoc margin or threshold. Existing production result remains
+2.39249ms overhead, no speedup. No neural safety, FLOPs reduction, quality
parity, novelty, policy repair or expanded reuse intervention is claimed.

Raw records: analysis/stage1_baseline_component_*_20261011.json.
Source drafts/snapshots: artifacts/remote/baseline_component_*_20261011.
No checkpoint tensor payloads were copied to local or evidence directories;
only JSON references and small loader source/image snapshots are preserved.
Next: associate independently declared references with actual installed weight
state under the private setup, finish runtime/launcher gates, then bounded
matched live validation only with all readiness and time-fit checks passed.
