# Geometry Candidate-Pool Opportunity Audit

Run: `artifacts/remote/stage1-cache-epoch-geometry-opportunity-20261003-host81-gpu1-1828`.
Temporal protocol: `cache-epoch`.

Offline replay of saved same-query correspondences and post-attention masks.
The existing restricted join is reproduced exactly before expanding the source pool.

| Stream | Calls | Restricted targets | All-source targets | Gains | Losses | Nonstatic origins | Nonstatic moved |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary | 9 | 112.22 | 152.89 | 40.67 | 0.00 | 40.67 | 0.00 |
| wrist | 9 | 32.11 | 61.89 | 31.44 | 1.67 | 15.00 | 14.67 |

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
| primary | 152.89 | 40.67 | 0.00 | 40.67 |
| wrist | 47.11 | 15.67 | 0.67 | 15.67 |

## Joint Temporal Trace

{"queries": 10, "cached_queries": 9, "cached_camera_samples": 18, "current_as_previous_samples": 0, "previous_differs_from_cache_epoch_samples": 0, "static_same_image_samples": 0, "model_tensor_changed_from_previous_query": 9}

## Next Experiment

Collect geometry plus selection on corrected cache-epoch queries, with source-slot
age/availability and both-camera attention/risk exclusions. Keep protocols distinct.
Measure hidden-state/action error at candidate boundaries in shadow mode, then
preregister a separate expanded-pool control before quality/latency runs.
Do not simply replace remaining_patch_ids with all patches in production.
