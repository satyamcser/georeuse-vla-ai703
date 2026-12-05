# Stage 1 Dynamic Wrist-Risk Policy Report

Date: 2026-10-01

## Scope

- Suite: LIBERO-Spatial.
- Tasks: `0..9` for the full-suite run; task `9` for threshold probes.
- Seeds: `7, 11, 13`; one trial per task/seed.
- Cache mode: `transport-target-filter-dynamic-wrist-risk`.
- No GPU training was launched.

## Dynamic Policy

The policy always applies GeoReuse to the primary camera stream. For the wrist stream, it applies GeoReuse only when the geometry trace is within all configured thresholds; otherwise that single stream/query falls back to the official VLA-Cache path.

| threshold | value |
|---|---:|
| max reuse rate | 0.60 |
| max transport rate | 0.60 |
| max target-collision rate | 0.20 |
| max mean pixel displacement | 64.0 px |
| min valid correspondence rate | 0.50 |

## Result Ladder

| experiment | scope | success | task 9 | mean step ms | primary reuse | wrist reuse |
|---|---|---:|---:|---:|---:|---:|
| Official VLA-Cache | full suite | 30/30 | 3/3 | 207.44 | 32.59% | 33.79% |
| GeoReuse transport-target mask | full suite | 27/30 | 0/3 | 204.57 | 31.09% | 13.53% |
| GeoReuse KV pruning-aware | full suite | 27/30 | 0/3 | 213.60 | 30.90% | 13.40% |
| Primary GeoReuse + static wrist fallback | full suite | 30/30 | 3/3 | 200.53 | 30.84% | 33.83% |
| Dynamic wrist-risk, loose thresholds | task 9 only | 0/3 | 0/3 | 268.82 | 32.06% | 27.78% |
| Dynamic wrist-risk, strict thresholds | task 9 only | 3/3 | 3/3 | 244.34 | 30.64% | 34.18% |
| Dynamic wrist-risk, strict thresholds | full suite | 30/30 | 3/3 | 217.79 | 30.91% | 32.33% |

## Risk-Gate Evidence

| run | wrist records | GeoReuse wrist queries | fallback wrist queries | within thresholds | low valid correspondence | high reuse | high transport | target collision | high displacement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Loose task-9 probe | 81 | 30 | 51 | 30 | 0 | 45 | 18 | 15 | 0 |
| Strict task-9 probe | 45 | 0 | 45 | 0 | 18 | 21 | 15 | 12 | 6 |
| Strict full suite | 375 | 24 | 351 | 24 | 159 | 123 | 87 | 96 | 57 |

Important: reason categories are not mutually exclusive. A single wrist query can violate multiple thresholds.

## Interpretation

- The loose task-9 gate failed `0/3` because it still allowed `30/81` wrist queries to use GeoReuse under unsafe correspondence settings.
- The strict task-9 gate recovered `3/3` by routing all `45/45` wrist queries to the official VLA-Cache wrist path while keeping GeoReuse active on the primary stream.
- The strict full-suite run reached `30/30`. Across the full trace it allowed `24/375` wrist queries to use GeoReuse and routed `351/375` risky wrist queries to fallback.
- This converts the static wrist fallback into an interpretable per-query policy with exact reasons for each fallback decision.
- Timing is still instrumentation-heavy and should be treated as engineering evidence, not the final optimized speed claim.

## Next Step

Run the dynamic wrist-risk policy through the KV transport path, then profile a non-tracing optimized path so latency claims count only the production work needed for the final GeoReuse runtime.
