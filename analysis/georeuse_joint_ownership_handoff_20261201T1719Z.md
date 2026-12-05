# GeoReuse Python ownership and case evidence, 1 December 2026

The full-inference, faithful VLA-Cache, and GeoReuse private entries now
have one end-to-end CPU regression that sends their actual evidence files
through sequential receipt verification and the paired report. The test
uses a fake policy and synthetic process exit and GPU observations. It
checks the real evaluator case, query source declaration, timing trace,
checkpoint-consumption status, and complete evidence mirror.

The new ownership helper composes the existing private observer wrapper
checks with the independently source-bound candidate hooks. The private
entry fixture verified the joined chain before initialization and during
the first private read, while the original predictor was still installed.
The final private read occurred after the candidate hooks were restored.
The helper verified the original exports after the private observers
were removed. An unowned initialization wrapper was rejected and left
in place. An initial test exposed that the fixture case lacked the
explicit task-suite and deferral declarations. Another exposed the stale
candidate scope after cleanup. The regression now checks both phases.

173 CPU tests passed across the receipt, handoff, reporter, timing,
private entry, Python witness, historical launcher, and source
reconciliation suites. The composed ownership code has only run in CPU
fixtures so far.

| Local file | SHA-256 |
| --- | --- |
| `baselines/vla_cache/matched_python_ownership.py` | `500cd33ed990cf930e549f80bf6b57a53e44a2892264b80db3410d91d7643491` |
| `tests/test_baseline_private_entry.py` | `92220ffb40924b417363495ef00462ebdfded5a7cd5bf7692e103b68264fb6a9` |
| `tests/test_stage1_matched_case_receipt.py` | `142f2602ffe0f9f2150b04c86de6574585292a03df1042494a57ba11bdc106c7` |

## Lab state and launch readiness

Fresh read-only SSH on `143.248.201.80` found the recorded owned PIDs absent.
Preparation PID `1767590` belonged to
`/rhome/satyam/projects/georeuse-vla/runs/stage1-private-preparation-20261201T1212Z`.
Launcher PID `1770788` and witness PID `1770800` belonged to
`/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
The witness mirror records return code 0 and release of
`GPU-e6d42277-b579-2ba5-ee45-43276e96c73e`. All seven archived files
passed SHA-256 verification, including the retained upstream config
backup. No new owned process, remote write, staging, or model launch.
The private checkpoint from the witness is spent.

The next live blocker is still the dated supervisor and its independent
comparison reference. The supervisor has to pass the active candidate
scope to the joined verifier during setup, use the unhooked scope for
the final read, and use owned waiter and same-GPU observations to build
the actual receipts. Staging capacity and complete duration and a frozen
run-specific protocol remain open. The ledger stays at 5 PASS and 3 UNKNOWN.
Matched live attempts and completions are both zero. The latest measured
end-to-end result remains GeoReuse **+2.39 ms/query** with **24/24 successes
per arm**. Formal Stage 1 remains uncertified and the authoritative
acceptance contract is absent.
