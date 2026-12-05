# Target Filter / KV Staging CPU Diagnosis

3 October 2026. Standalone candidate only; rollout sources were not changed.

The production KV bridge separately scans the same cached geometry plan for
accepted target IDs and for cache moves. An isolated subclass combines those
passes while retaining target attention exclusion, sorted unique token IDs, source
rotation, transport action checks and move order. The wrist-risk wrapper is inherited
unchanged. No renderer or GPU job is used for this probe.

## Verification

576 configurations matched tokens, move lists, geometry joins and risk decisions:
two streams, four correspondence patterns, four candidate counts, three attention
sets, three risk thresholds and dataclass/mapping input forms. Missing-correspondence
behavior was checked separately. Nonfinite cases produce NaN diagnostic metrics
in both paths; comparison uses NumPy's NaN-aware structured assertion rather than
ordinary NaN equality. Initial ordinary equality failed for identical NaN metrics;
the corrected check passed locally and remotely. Server ruff passed.

21 alternating-order paired blocks, 100 calls each, after warmup. Geometry joins
are cached before timing; this measures filtering/staging and draining only.

| Candidate count | Local current / single-pass us | Server current / single-pass us |
|---:|---:|---:|
| 32 | 17.331 / 11.886 | 51.351 / 37.080 |
| 128 | 56.726 / 41.795 | 181.863 / 139.923 |
| 256 | 106.533 / 80.352 | 340.247 / 268.561 |

Raw samples and source hashes:
`stage1_filter_staging_cpu_local_20261003.json` and
`stage1_filter_staging_cpu_server_20261003.json`.

## Decision

Defer runtime integration for now: server savings are 0.042 ms per stream at 128
candidates, a modest component gain compared with millisecond-scale capture and
correspondence overhead. The candidate also changes the meaning of staging timing
(it includes filtering) and lowers join-cache-hit counters; an integration would
need explicit instrumentation treatment and focused production tests.

No full-query speedup is inferred. Next prioritize the correspondence/capture path,
keeping forced fresh observations, geometry selection and wrist-risk semantics.
