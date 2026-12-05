# Stage 1 Initialization Attempt Report

Date: 17 October 2026. Status: **Stage 1 is not certified**.

## Result

One permitted initialization-only GPU witness ran on `.81` GPU0, physical UUID
`GPU-0e46d149-8a00-bc4c-26a6-2a0dae28eb68`. The original private policy
initialized and returned the expected five-component tuple. All six required
files completed exactly one loader call: four model shards, the proprio
projector and the action head. The witness requested zero inference and zero
`get_action` calls.

The witness was rejected during post-setup validation with
`ValueError: Actual required-role source set differs from independent reference`.
The failure was preserved. No second GPU attempt was made. Owned hooks were
restored, the dynamic module cache was unchanged, the runner and launcher
exited, and GPU0 returned to 24,091 MiB free, 0% utilization and no compute
occupants. The failed evidence was mirrored locally with exact hashes.

## Preserved File Effect

A complete post-initialization audit reread all 268 original source files and
all 25 expected private files. The original source tree is unchanged. Every
expected private file also remains byte-exact, regular, single-link and inode-
distinct from its source. Upstream initialization nevertheless added one file
inside the private checkpoint:

- `config.json.back.20261017_200804`
- 60,711 bytes, mode `0664`, link count 1
- SHA-256 `bcb688a66f3e94a42311b77d37b7e1484886701f7b2aa8e36d165dfccac92ae6`

The added file is preserved. It was not deleted, renamed, hidden or repaired.
The private copy is explicitly **non-reusable**, and the complete real-CLI
file-effects gate fails for this attempt. Audit SHA-256:
`bb84fd9b02ceef59c901ead8b7eea6e8471fbda8cac1d88321261ce7a1e86e75`.

## Root Cause And Correction

The 35-source runtime declaration omitted two callables that the pinned
`baseline_runtime_graph._snapshot` implementation directly places in its
source-collection list: `_inspect_callables` and `file_pin`. This was derived
from the archived pinned source AST and exact manifest callable origins, not
from candidate runtime state and not by unioning the broad 45-source manifest.

The corrected v4 reference contains 37 runtime sources. It adds only:

- `analysis/stage1_baseline_input_audit.py`
- `georeuse/experiments/baseline_runtime_capture.py`

The complete 49-source composition reference is byte-for-byte unchanged. A
second projection check reconstructs all 37 paths from the manifest's exact
registered classes/MROs, wrappers, globals, generated bindings and Prismatic
observer callables. The eight excluded paths are exactly the full-policy/RNG
observer sources outside `PrismaticRuntimeWitness`.

Local and contained remote tests both pass: 30 tests plus 32 subtests. Remote
reproduction emitted the exact same v4 SHA-256
`52eeec23c72edadaf095d09b10e277703b4103d2401830b2b0af7e45415b6ac4`
and projection-evidence SHA-256
`6bebfacc7d8e1967825745e6667652962f0255af91a4f3c3b1224bea3cf3c3f5`.

## Gate Status

Complete gates: **1 PASS, 2 FAIL, 5 UNKNOWN**. The GPU exit/mirror gate passes;
the actual Python source/config and real-CLI file-effects gates fail for this
live attempt. The other five gates remain unknown because the source rejection
prevented accepted post-setup state, consumption and backend evidence. Matched
inference was not admissible and was not run. No authoritative tolerance/
statistical acceptance contract exists, so formal Stage 1 certification
remains **NOT CERTIFIED**.

The detailed machine-readable ledger is
`analysis/stage1_gate_ledger_20261017T1116Z.json`.
