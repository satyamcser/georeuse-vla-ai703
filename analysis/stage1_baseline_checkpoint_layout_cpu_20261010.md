# Private Baseline Checkpoint CPU Contract

10 October 2026,22:34KST. No real checkpoint copy, model, simulator, renderer,
rollout, GPU job or training was launched. This is preparation/verification
tooling only, not validation of the pretrained loader or a new baseline result.

## Implemented Contract

`georeuse/experiments/baseline_checkpoint_layout.py` provides three separate
operations: a pure layout plan, explicit opt-in independent byte copies, and
post-setup file-effect verification. Preparation/verification default off before
inspection or writes; enabled calls require the exact boolean `True`.

The independent source manifest, allowed project root, separate new staging
root and explicit copy-byte budget are mandatory. Source membership and complete
content hashes are checked before preparation. Every copied file has matching
length/content and a distinct storage inode; no symlink, hardlink or explicit
reflink operation is used. Source growth aborts before excess bytes are written.
Original metadata/membership changes reject the result. Existing roots are never
overwritten, and failure intent/status/partial files remain for inspection.
Missing completion status must never be treated as successful preparation.

Historical download-cache files and recognized config/model-source backups are
recorded as omissions, not removed from the original. An unrecognized backup
fails closed because filtering it could silently change checkpoint discovery.
The checkpoint basename is preserved; staging journals live beside its folder,
not inside model inputs. A future evaluator evidence root remains separate and
new, matching the existing timing entry's unique-root contract.

Post-setup verification requires original copy pins and two independent current
model-source roles outside both checkpoints. It predicts the pinned loader's
exact `auto_map` serialization, conditional model/config source replacements and
backup counts/content. Unexpected output, file removal, changed weights,
symlinks, shared inodes, extra/missing/altered backups, forged copy records and
changed original/source-code files fail closed. It never repairs a mismatch.

This is file-effect accounting, not a sandbox for arbitrary code: it cannot
prevent an unrelated process or an unvalidated future loader from writing
elsewhere. Before live use, the source-pinned loader/import/runtime contract,
write containment, actual loaded-source provider and process/device guards are
still required. Independent copies specifically remove the shared-checkpoint
write channel present with a hardlink or writable symlink. They do not prove
that a live model consumes the intended copies or cached Python module bytes.

## CPU Evidence

Twenty-eight new cases exercise preparation/default-off/budget/path/pin/failure
contracts and the exact pinned upstream `update_auto_map`, `_handle_file_sync`
and `check_model_logic_mismatch` AST functions on tiny FAKE files. The source
hash is verified before execution; the real model-loading function is not run.
The original source-selection walk is exercised with a temporary fake
`prismatic` working directory, restored afterward. Both mismatch and already
canonical/identical-source cases pass, including unconditional config backup.

All110 selected combined tests pass locally in0.376seconds and on the original
CUDA-hidden remote CPU runtime in2.690seconds. Ruff check/format pass. Earlier
import-order failures and intermediate successful107/109-test records are
retained separately; final evidence is
`stage1_baseline_checkpoint_layout_complete_checks_20261010.json`.
No tensors, policy/cache/actions, RNG/counters or production settings were
modified by integrating this helper: it is not yet connected to a live entry.
Fake-file tests must not be counted as model/rollout or quality measurements.

## Real-Data Plan, Not Execution

`stage1_baseline_checkpoint_copy_plan_20261010.json` is generated only from the
existing verified real-input manifest. It names25 active files and243 explicit
historical omissions, requiring15,939,159,399 bytes (14.8445GiB) of additional
logical storage if eventually materialized. It is an illustrative nonlaunchable
plan, not a reservation or an executor input; its added report metadata is not
the strict helper API's unmodified plan dictionary.

No such directory or weight copy was created on either machine. Source metadata,
model weights,192 backups and51 cache files remain untouched. The safer copy
strategy has a storage/time cost: free-space checks, preparation/hash time and
job/window fit need explicit validation before live use. No automatic storage
cleanup is added or authorized. The previous read-only-reference idea is not
claimed to enforce read-only access and was not implemented.

## Remaining Gates

NEXT CPU-tested actual runtime/model-source provider and its opt-in connection
to the separate timing entry, including actual-loader consumption and owned
cleanup/noninterference. Then a separately guarded launcher, capacity/duration
fit and genuinely missing matched baseline coverage. Formal Stage1 reference,
tolerance and statistical adequacy remain undefined; an asynchronous
clarification was requested once while CPU work continues. No post-hoc threshold
or implicit new permission is inferred from a missing answer.

Decoder evidence stays closed. Original Stage1 acceptance remains open and
expanded reuse/intervention unsupported. Latest production+2.39249ms overhead
is unchanged; no speedup/quality parity/neural safety/FLOPs reduction is claimed.
Protected original/upstream/production files remain unchanged. No active own job.
Same01:19:33KST deadline/full00:39:33/tiny00:59:33;noimplicitrenewal.
