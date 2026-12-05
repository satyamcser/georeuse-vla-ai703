# Geometry Candidate-Pool Opportunity Audit

Run: `artifacts/remote/stage1-georeuse-kv-transport-target-filter/with-georeuse-kv-transport-target-filter-tasks-0-trials-1-seed-7-20260930`.
Temporal protocol: `historical faithful-upstream; no corrected-protocol inference`.

Offline replay of saved same-query correspondences and post-attention masks.
The existing restricted join is reproduced exactly before expanding the source pool.

| Stream | Calls | Restricted targets | All-source targets | Gains | Losses | Nonstatic origins | Nonstatic moved |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary | 9 | 85.22 | 151.44 | 66.22 | 0.00 | 66.22 | 0.00 |
| wrist | 9 | 31.89 | 57.22 | 28.56 | 3.22 | 12.33 | 11.56 |

## Limits

- Single-episode diagnostic, not quality/latency evidence; see protocol and provenance.
- All-source expansion changes the collision pool: losses are preserved, not hidden.
- Recorded attention exclusions applied after collisions, matching existing order.
- Attention ranking is from prior-query attentions, not fresh current-query attention.
- Static selection has top-k budget: exclusion alone does not prove visual instability.
- Attention-origin candidates are counted separately, not endorsed for runtime reuse.
- Nonstatic means source INDEX outside current static/attention masks; not old-frame motion.
- KV age/availability, coherence, position and hidden-state error unmeasured.
- No wrist-risk fallback applied: counts are opportunities, not production reuse.
- Geometry validity is not a safe-neural-reuse oracle, FLOPs saving or speedup.

## Source-Attention-Excluded Shadow Pool

A separate offline pool excludes attention indices at both source and target.
This is a diagnostic comparison, not a validated production policy.

| Stream | Eligible targets | Gains | Losses | Additional nonstatic origins |
|---|---:|---:|---:|---:|
| primary | 151.44 | 66.22 | 0.00 | 66.22 |
| wrist | 42.56 | 12.89 | 2.22 | 12.89 |

## Next Experiment

Collect geometry plus selection on corrected cache-epoch queries, with source-slot
age/availability and both-camera attention/risk exclusions. Keep protocols distinct.
Measure hidden-state/action error at candidate boundaries in shadow mode, then
preregister a separate expanded-pool control before quality/latency runs.
Do not simply replace remaining_patch_ids with all patches in production.
