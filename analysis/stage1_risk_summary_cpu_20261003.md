# Risk Summary CPU Diagnosis

3 October 2026, approximately 15:09 KST. CPU only; no runtime integration or GPU launch.

## Question

`SameFrameGeometryTracer.wrist_risk_decision` recursively converts two frozen,
flat dataclasses to dictionaries before invoking the unchanged risk policy.
Could shallow field reads remove a meaningful part of the remaining +3.314 ms
full-query overhead?

## Method

Isolated candidate reads every field of the exact `TokenCorrespondenceSummary`
and `PostAttentionGeometryJoinSummary` types. Subclasses and other dataclasses
retain recursive copying; mappings retain identity. No fields, thresholds,
diagnostic metrics, policy branches or sensor refreshes are removed.

Reference uses the runtime's current `asdict` calls. Alternating-order paired
CPU measurements use 21 blocks of 250 evaluations, after warmup. Joins and
correspondence are prepared beforehand and excluded from the timed region.

256 decision-equivalence configurations cover both streams; same, moved, mixed
and nonfinite correspondence; 0/32/128/256 candidates; four threshold settings;
and supplied versus absent correspondence summaries. NaN diagnostics are compared
with NumPy's equal-NaN assertions, not ordinary dataclass equality.

## Results

| 128 Candidates | Recursive Copy + Policy | Shallow Fields + Policy | Paired Median Change |
|---|---:|---:|---:|
| Server primary | 21.946 us | 5.662 us | -16.270 us |
| Server wrist | 24.427 us | 7.900 us | -16.520 us |
| Local primary | 2.938 us | 2.239 us | -0.708 us |
| Local wrist | 3.899 us | 3.188 us | -0.701 us |

All 256 configurations matched locally and remotely. Four focused server tests
passed, including independent output dictionaries, mapping identity, and recursive
copy preservation for subclasses with mutable nested fields. Ruff passed after
two line-wrap fixes. The JSON benchmark hashes identify the pre-line-wrap source
snapshot; those formatting-only fixes did not change the measured implementation.
Server Python is 3.10.21; local Python version is recorded in the local JSON.
Differences between machines/interpreters are not causal Python-version evidence.

## Decision

Defer runtime integration and GPU validation. About 0.033 ms of synthetic savings
per primary/wrist pair is small relative to the measured +3.314 ms overhead and
rollout timing variation. This is not a rollout benefit, not a compute ceiling,
and not a reason to reduce the original research scope. Preserve the candidate
for a later justified batch of bookkeeping changes.

Existing component evidence puts correspondence around 0.260 ms per camera and
correspondence aggregation around 0.089 ms per camera on this server. Those earlier
CPU measurements exclude rendering, policy selection and GPU application; cProfile
cumulative buckets overlap. Mandatory fresh sensor capture remains unchanged.
The next useful diagnostic is the KV application path at representative model
shapes, especially index transfer/allocation and per-layer copies. CPU timings
cannot establish its GPU cost; any short device probe requires fresh seven-host
inventory and the standing occupancy/deadline safeguards.

## Evidence

- `analysis/stage1_risk_summary_cpu_benchmark.py`
- `tests/test_risk_summary_cpu_candidate.py`
- `analysis/stage1_risk_summary_cpu_local_20261003.json`
- `analysis/stage1_risk_summary_cpu_server_20261003.json`
- Earlier component breakdown: `analysis/stage1_capture_correspondence_cpu_private_buffer_server_20261003.json`
- Latest full-query evidence: `analysis/stage1-paired-20261003-host80-gpu0-se3-finite-validation_report.md`
