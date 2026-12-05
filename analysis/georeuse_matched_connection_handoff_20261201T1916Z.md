# GeoReuse matched-case connection, 1 December 2026

The comparison now has one private case connection for full inference,
faithful VLA-Cache and GeoReuse. It verifies ownership before the original
initializer, during the first private runtime read, and after the owned
hooks have been restored for the final read. The controls explicitly own
and restore the no-video wrapper. Only GeoReuse admits the geometry,
temporal, selection and prediction hooks. The connection records the
initializer and private-read counts, rejects invalid policy-consumption
status and preserves the original exception when a guard refuses a case.
The outer supervisor still owns launch authorization and the device and
runtime guards.

The case input binder checks the exact prepared copy, the upstream
checkpoint manifest, shared initial state files and fingerprints,
query-source pins, evaluator settings, and evidence location against the
frozen case. It rejects a swapped preparation, altered state or source
pins, baseline condition drift, and a foreign evidence path. It performs
no live device or launch authorization.

207 focused CPU tests passed. The three-condition fixture used the real
evaluator hooks and private entry around a fake policy. Both control
scopes restored the original video function with no candidate hooks.
The GeoReuse scope owned the prediction wrapper during the rollout and
restored it before the final private read. A guard refusal preserved the
original error and performed zero initialization and zero reads. An
existing evidence directory was left untouched. Initial fixture runs
exposed a self-referential initializer wrapper and an extra timing
source pin from the simulated initializer. The initializer now keeps
its reflective identity in the owner, and the fixture pins only the
actual query chain.

| Local file | SHA-256 |
| --- | --- |
| `baselines/vla_cache/run_libero_matched_connection.py` | `164445a42c8a66575b3f4546f55fe073f68db0a79fd701875358cbbe41035042` |
| `baselines/vla_cache/run_libero_baseline_timing.py` | `5f11a5b8944f6df981a02aa1f42e307e0ad13b718a01046e60364e214cde9600` |
| `baselines/vla_cache/run_libero_subset_eval.py` | `d4f8b821e8c1196742a25389648933cdbc55301cd8ada995152cc3adb5780d37` |
| `analysis/stage1_matched_case_inputs.py` | `e7913c546310214f4ccda95e723db32d0ff295483943d69ee027d4f11bb1fab5` |
| `analysis/stage1_matched_python_book.py` | `35fd2c473776461f4312f77b26d9301655842114e09c6229947229d5c08d6f74` |
| `analysis/stage1_matched_python_book_20261201T1912Z.json` | `69e33d47066e8226b2f9014ae7acd00865fd8addcca631f0ca9c4c7e0502a139` |
| `tests/test_baseline_private_entry.py` | `a46df9208388de083e0b18bfbaaa126e93f3c3ad2d2da7ddc302f66760a70f54` |
| `tests/test_stage1_matched_case_handoff.py` | `8aaec790ea3e84cfbc619ebdadb2ea02f27d6e8737c61ec152a942ea59712809` |

## Lab result

The updated run-local overlay passed the contained import-only audit on
`143.248.201.80`. It checked 67 class exports, 19 endpoints, 614 method
origins and 127 compiled source files. CUDA visibility was empty,
Torch CUDA remained uninitialized, and model construction and inference
counts were both zero. Supervisor PID `1896125` and Python PID
`1896126` exited 0 and were confirmed absent. The exact root is
`/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-python-import-audit-20261201T1913Z`.
The book SHA-256 is
`036014e07016ab16b212397571030af9750feed62b4db23aa6d0937d2072383e`.
Seven result files matched on both sides, manifest SHA-256
`04acc5214c264480851678b8d0952034acc4747c4074500d9f4311dc7b580948`
and result SHA-256
`b5af9c23e8dfaf4680bb8ca406faf788bd0ef7417c0bcb8d8a0894b05c28840c`.
Remote writes stayed in this audit root.

All previously recorded process PIDs were absent in the initial .80
check. There are no active owned jobs. The shared filesystem reported
137,954,852,864 available bytes at 99% use. Three fresh checkpoint copies
would require 47,817,478,197 bytes before other writes. Quota and the
full bounded live duration are still open. No new private copy or GPU
work was launched.

The remaining runner work is to wire the input binder, private case
connection, and existing exit/receipt checks to the dated supervisor
and real policy reader. The lab audit proves the revised pre-initialize
Python reference, while the executed evaluator ownership tests used
CPU fixtures. Live query noninterference, staging and duration, and
the final run-specific declaration keep the ledger at **5 PASS and
3 UNKNOWN**. Stage 1 remains uncertified. The last measured result is
**+2.39 ms/query** against official VLA-Cache with **24/24 successes
each**. Matched live attempts and completions remain zero.
