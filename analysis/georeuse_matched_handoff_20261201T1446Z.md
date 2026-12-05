# GeoReuse three-condition handoff, 1 December 2026

The last owned job remains the accepted initialization-only witness on .80,
under `/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
Launcher PID 1770788 and witness PID 1770800 were confirmed absent again.
The recorded return code is 0, GPU release was verified, and all seven
mirrored files passed SHA-256 checks. This wake made read-only checks on .80
and launched no remote, model or GPU job.

## Verified offline

- `analysis/stage1_matched_case_handoff.py` validates the frozen full-inference,
  faithful-cache and GeoReuse order, same host and physical GPU UUID, matching
  task and state denominators, common timing rules and distinct preparation
  and run roots. It checks the remaining case budgets against the declared
  window. The next case requires independently pinned receipts from all
  preceding cases and the same verified mirror manifest. Timing order includes
  completion of exit, GPU release and evidence verification. The handoff
  does not reserve or authorize a GPU.
- `analysis/stage1_matched_timing_report.py` can now consume the same frozen
  protocol and all three verified receipts. It compares mirrored query traces
  and independently predeclared input and source manifests by exact digest
  before computing paired timings. Episode failures and empty warmed
  denominators stay in the report. The report has descriptive paired
  latency distributions and no inferential interval.
- 166 CPU unittest cases passed, including regressions in
  `tests/test_stage1_matched_case_handoff.py` and
  `tests/test_baseline_timing_report.py`. A negative fixture demonstrated
  that the next case cannot proceed after runner exit when release and mirror
  verification finish after its proposed start. Changed protocol, trace and
  source bytes also failed the checks.

## Capacity and next gates

The .80 project was writable and reported 166,076,612,608 available bytes
at 99% filesystem usage. Three copies of the previously audited 15,939,159,399
checkpoint bytes would consume 47,817,478,197 bytes before other writes.
This is a point-in-time filesystem observation. Quota, remaining capacity
and peak usage still need a check immediately before staging. The earlier
91.3-second copy phase and 277.7-second initialization-only run do not bound
private rechecks or three live comparisons.

The dated supervisor still needs to bind the full live reference, enforce
the eight gates and perform actual inventory, bounded launches, file and
process verification, and receipt generation. No new launch declaration was
frozen. The ledger remains 5 PASS and 3 UNKNOWN. No new performance or task
result exists. The latest end-to-end result remains GeoReuse +2.39 ms/query
with 24/24 successes per arm. Stage 1 remains uncertified.
