# Native Export Identity CPU Evidence

Completed 11 October 2026, 03:11 KST; working implementation 1.119.
Authorized window still ends 07:22 KST; no implicit renewal.

## Result

Separate default-off export/file identity helper is CPU-validated. Nineteen new
controls bring the selected suite to 245 tests: local 1.943s, original server
environment 10.569s, both pass. Ruff lint/format explicitly covers the helper,
tests and reproducible CPU probe. Existing helpers and protected files unchanged.

The helper inspects supplied ordinary modules and raw export paths only. It
checks registry/owner/export identity, bounded roles/paths, supported native
constructor/descriptor metadata, extension suffix/ELF header, unique streaming
file hashes and Python observer sources. Revalidation latches failures. Default
False/None does not inspect inputs; close releases references; foreign changes
are neither repaired nor overwritten. No hooks or native operator calls occur.

Tests cover invalid schema/reference, aliases, raw lookup without lazy getters,
registry/export replacement, no silent restoration, ELF/file guards, one hash
per unique image without read_bytes, copied summaries, close/reference release,
native metadata and actual CPU Torch export identity/RNG/CUDA state controls.

## Actual CPU Discovery

`analysis/stage1_baseline_native_cpu_probe.py` saves three explicit roles: math
sin, Torch functional linear and scaled-dot-product attention. Local Torch is
2.11.0+cu128; original remote Torch is 2.2.0+cu121. Each environment validates
its own export/file identity, not cross-environment numerical equivalence.
Python/Torch RNG unchanged; CUDA uninitialized before/after; zero GPU launches,
zero model inference calls. Discovery snapshots are NOT independently declared
runtime references and cannot authorize inference.

Remote Torch `_C.cpython-310-x86_64-linux-gnu.so` is 37,857 bytes, SHA-256
`1c5e0d6a312a59dc2c8587eac79ffa3eedcc416e79d1b688cbaf2fff02278472`.
Remote math image is 246,432 bytes, SHA-256
`f172f17084303ba558b384151e64edfd75b0ac98e4392e21f5c5455f410ff246`.
Six observed source/image files totaling 530,467 bytes were exclusively archived
under `artifacts/remote/baseline_native_loaded_sources_20261011` and mirrored.
Before documentation updates, all 64 prior local and remote delivery hashes
matched. Native binary snapshots do not replace the missing full backend gate.

## Negatives And Limits

Initial fixture run: 18 pass/1 error because a Mock file-pin callable is not
supported by the source inspector. Fixture corrected to a Python wrapper;
negative retained. First combined test run passed 245 tests but lint command
covered only four existing entry files, not the new files. Explicit new-file
lint/format then failed on formatting; preformat sources and failure retained.
Only the two new files were formatted; final combined checks include them and
pass. The separately added probe also passes explicit lint/format and actual
CPU execution. No source hash changed during final checks.

Module file metadata and object identity do NOT prove mapped image memory,
transitive ELF dependencies, libtorch/CUDA/cuDNN implementations, actual VLA
required-role coverage, installed model weights or checkpoint-byte consumption.
The small Torch extension delegates to unverified libraries. Safetensors,
tokenizer, processor, action/proprio component and full inference dependencies
are not certified by these three roles. No actual VLA model was initialized.
This helper is not connected to the live private entry and is not a GPU CLI.

All transitive-backend, weight-state, VLA-provider and Stage 1 certification
flags remain false. Formal baseline reference/tolerance/statistics and broader
coverage remain open. No post-hoc threshold, policy repair or expanded reuse.
Latest corrected production measurement remains +2.39249ms overhead, no speedup;
no neural safety, FLOPs reduction, quality parity or novelty claim.

## Handoff

Next: resolve actual required model/processor/config/global/native roles from
exact loaded sources, connect the supplied private-entry reader and explicit
loader contracts, then guarded launcher/import containment/storage-hash-duration
fit and a distinct bounded matched live validation only if all gates pass.
No real 15.94GB private checkpoint copy, training, GPU/VLA/renderer/rollout launch
or active own job. Full cutoff 06:42, tiny cutoff 07:02, deadline 07:22 KST.

Raw evidence uses the `stage1_baseline_native_bindings_*_20261011.json` prefix:
initial checks, prior remote hash precheck, combined and final checks, explicit
lint negative, format record, local/remote discovery, probe checks and source
archive. Preformat snapshots are under
`artifacts/remote/baseline_native_bindings_preformat_20261011`.
