# GeoReuse generated model validation, 1 December 2026

The comparison Python verifier now accepts the generated model class
only when the independent reference explicitly declares the original
model export, GenerationMixin and the factory. It reuses the exact class
shape and namespace check from the accepted initialization path and
requires the same generated class across reads. All other roles retain
their identity checks. CPU controls rejected a plain model class under
the generated declaration, a modified class namespace, a recreated
class, a replaced or missing factory, an unknown child and an
undeclared instance method. The positive control preserved model
state and Python RNG. Across 11 related suites, 203 tests passed.

Pinned source files supplied the GenerationMixin and factory
declarations. The new class projection recovered 59 classes, 17 named
roles and 567 method origins from 31 hash-matched files in the
independent archived runtime manifest. The archived runtime manifest
hash matches the accepted initialization reference. The projection
distinguishes property accessors and includes the manifest-declared
generated config methods. It is a static input. The fresh dynamic module
paths, live descriptors and decorators, global-source closure and
instance-installed forward bindings still need to be checked.

| Local file | SHA-256 |
| --- | --- |
| `georeuse/experiments/baseline_python_reference.py` | `b7ba467971a46cc945fc79fbaf7fc055c57f7b596410875a9f9749c40e8f6e1b` |
| `tests/test_baseline_python_reference.py` | `b1444e1a5b55f05a364edf304f2b9f91e567d0ef8873e7e3b2f277ecfe5f82c6` |
| `analysis/stage1_matched_generated_model_reference_delta_20261201T1810Z.json` | `b57ad342604c2a1eb41fe875f7cd289403c5e4580034e797975cd133e110c875` |
| `analysis/stage1_matched_policy_class_projection_20261201T1812Z.json` | `1f51a4a0b228767a9ba910f1b3f4f81eea03191b4001de791de90dff95c37bed` |
| `artifacts/source-preservation/20261201-matched-python-reference/georeuse/experiments/baseline_python_reference.py` | `678951a652ae7b8a7a7c8b5539ffe18bf3c9b33d32763ba7fdcea67f8d0e43d9` |

## Lab status

Read-only SSH confirmed that PIDs `1767590`, `1770788` and `1770800`
are absent on `143.248.201.80`. The preparation root was
`/rhome/satyam/projects/georeuse-vla/runs/stage1-private-preparation-20261201T1212Z`.
The launcher and runner used
`/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
The accepted witness exited 0 and its saved record verifies release of
`GPU-e6d42277-b579-2ba5-ee45-43276e96c73e`. All seven listed witness
files passed a fresh local SHA-256 check, including the preserved
config backup. No new owned job, model inference or remote write was
started. The comparison changes and source projections are local.

## Resume

Join the new class catalog, generated-model delta and pinned instance
wrapper records in the independently declared comparison book. Verify
actual loaded objects and source closure under contained CPU imports.
Then bind the dated guarded comparison to fresh private preparations,
same-GPU inventory, measured staging and duration budgets, and the
frozen protocol. The gates remain **5 PASS, 3 UNKNOWN**, including live
query ownership and noninterference, staging capacity and duration,
and the frozen run-specific protocol. Matched live attempts and
completions are zero. Formal Stage 1 remains uncertified. The last
measured result remains **+2.39 ms/query** versus official VLA-Cache
with **24/24 successes each**.
