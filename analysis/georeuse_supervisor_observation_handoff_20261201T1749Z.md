# GeoReuse exit observation and Python reference, 1 December 2026

The comparison supervisor now has a tested function that waits on its own
subprocess object, records its actual PID and return code, and samples
the selected physical GPU after exit. A bounded timeout uses the child
handle. Nonzero exits, missed deadlines, compute occupants and incomplete
VRAM release stay in the observation and prevent a successful receipt.
The function leaves launch approval and process creation to its caller.
The evidence manifest now hashes the finished evaluator's contained file
tree before transfer. The receipt verifies the mirror bytes against it.

178 CPU tests passed. Five supervisor tests use real CPU children and
simulate GPU observations. They cover normal and adverse returns, timeout
and reaping, incomplete release, a PID supplied without a process
handle, and a foreign host declaration. The three-condition private-entry
fixture uses the resulting on-disk manifest and rejects symlink evidence.
These tests exercised no real GPU post-exit path.

The independent Python reference delta extends the eight candidate
endpoints with seven original initializer, rollout, loader and observer
endpoints. It declares four observer class MROs and 33 exact methods.
All 13 source hashes matched their mirrors, and a CPU-only import
verified the four local observer classes and all 33 methods without
importing Torch. The current .80 upstream evaluator, component loader,
Transformers loader and historical wrapper-reader source hashes all
matched the independently archived bytes. The first verification
exposed two missing local mirror entries inherited from the candidate
delta. They were added and all 13 checks then passed.

| Local file | SHA-256 |
| --- | --- |
| `analysis/stage1_matched_case_observation.py` | `07c7d0b73ba669934839f2406bcbaca2a3718cb52255b755f6bf0198182ca85a` |
| `analysis/stage1_matched_case_receipt.py` | `a7e157e483f9fc52d2b6cbeb257f4f14f119f5b383bb7b0eddf87d4c8f4d199b` |
| `tests/test_stage1_matched_case_observation.py` | `8b43122b69649ae56164a84e1d27305ab3cba32fd4db84f9f0c85a9100380627` |
| `tests/test_stage1_matched_case_receipt.py` | `477a9527c99087b402602b8f77626a0d6bba2127d44e364d1b15caf9e1d6dfb2` |
| `analysis/stage1_matched_python_reference_delta_20261201T1746Z.json` | `d872bae1643afe9b1b3195c97c9719e978ac9cfac5c2991b3d0bae77a7f6effd` |

## Exact job state

The fresh .80 PID query found no recorded owned processes. Preparation
PID `1767590` belonged to
`/rhome/satyam/projects/georeuse-vla/runs/stage1-private-preparation-20261201T1212Z`.
Launcher PID `1770788` and witness PID `1770800` belonged to
`/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
The witness exited 0 and released
`GPU-e6d42277-b579-2ba5-ee45-43276e96c73e`. All seven archived files
again matched SHA-256, including the preserved upstream config backup.
The fresh filesystem reading was 149,482,897,408 bytes available at
99% use. Three fresh checkpoint copies would require 47,817,478,197
bytes before other writes. Quota and complete duration remain open.
No new owned job, staging, remote write, or inference was initiated.

## Next live blocker

The accepted initialization witness bound a generated model class with
the original export and `GenerationMixin` as its exact direct bases.
The historical comparison Python witness's `_roles` currently requires
the final class to be the pre-initialization export by identity.
A matching export declaration alone would therefore reject the accepted
live model shape. Use the existing exact generated-class validator in
`baseline_prismatic_runtime.py` with independently bound factory, mixin
and base identities when connecting the new Python comparison reference.
Keep the strict identity rule for the other roles. The closure still
needs the original policy class and source declarations, dated guarded
connection, staging bounds, fresh hardware checks, and a frozen
comparison protocol.

The ledger remains **5 PASS, 3 UNKNOWN**. Matched live attempts and
completions are both zero. GeoReuse's latest measured result remains
**+2.39 ms/query** against official VLA-Cache with **24/24 successes each**.
Formal Stage 1 remains uncertified. The comparison and deliverable
refresh are pending.
