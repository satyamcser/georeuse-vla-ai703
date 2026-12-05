# GeoReuse case receipts, 1 December 2026

The new receipt builder binds a completed case to its frozen inputs, private
preparation, runner PID, and physical GPU UUID. It requires a zero runner exit,
an observation of the same GPU with zero compute occupants after exit,
matching bytes for the entire independently pinned mirror manifest, verified
private checkpoint consumption, and a complete timing report. The next case
can use that receipt only after release and mirror verification. The builder
validates supplied records offline. The process owner still has to collect
those records on the selected host.

172 CPU tests passed across the receipt, handoff, paired report, query timing,
private entry, Python reference, launcher and source reconciliation suites.
The paired report regression now goes through receipt generation with three
captured CPU fixture traces and the actual trace validator. Negative tests
preserve adverse outcomes for the wrong device, an occupied device, premature
release, missing or changed mirror evidence, a changed condition declaration,
out-of-order completion, and an initialization-only record substituted for a
comparison run.

| Local file | SHA-256 |
| --- | --- |
| `analysis/stage1_matched_case_receipt.py` | `0a1d90ef077c3290570ab1fba62c5d5fa6f6d90f5b13e56a475ca24578ddaa54` |
| `tests/test_stage1_matched_case_receipt.py` | `740fe23f5f8c92c72b66988782ec83c29c37aa777a6f12df5c641edae35b185d` |
| `tests/test_baseline_timing_report.py` | `ba09d2cc583c4d5f8596c3a14d9a8d7a1dd00b63398316e13ace5c93832d28dc` |

## Exact job and storage state

- A fresh read-only check on `143.248.201.80` found all three recorded owned
  PIDs absent. Preparation PID `1767590` belonged to
  `/rhome/satyam/projects/georeuse-vla/runs/stage1-private-preparation-20261201T1212Z`.
  Launcher PID `1770788` and witness PID `1770800` belonged to
  `/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
  The mirrored witness records exit code 0 and GPU release. All seven
  previously captured mirror files passed SHA-256 again this wake, including
  the upstream config backup. That private copy is spent.
- The .80 project was writable. The shared filesystem reported
  165,417,058,304 available bytes at 99% use. Three fresh copies at the
  measured checkpoint size would use 47,817,478,197 bytes before
  logs and caches. Quota was unverified because the host lacks the
  `quota` command. No staging or new remote, model or GPU job was launched.
- Matched live attempts and completions remain zero. The gate ledger stays
  at 5 PASS and 3 UNKNOWN. The open gates are live query ownership and
  noninterference, staging capacity and complete run duration, and the
  run-specific predeclared matched protocol.

The next work is to bind the independent comparison reference and the three
programmatic entries in the dated supervisor, then use its owned waiter and
same-device snapshot to supply the receipt builder. The historical launcher
is expired. The last measured end-to-end result remains GeoReuse
**+2.39 ms/query** versus official VLA-Cache with **24/24 successes per arm**.
Formal Stage 1 remains uncertified. The authoritative acceptance contract is
absent. The comparison and final presentation refresh remain pending.
