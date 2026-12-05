# Stage 1 KV Dynamic Wrist-Risk Report

Date: 2026-10-01

## Scope

- Suite: LIBERO-Spatial.
- Tasks: `0..9` for the full-suite run; task `9` for the failure-case probe.
- Seeds: `7, 11, 13`; one trial per task/seed.
- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.
- No GPU training was launched.

## Result Ladder

| experiment | scope | success | task 9 | mean step ms | primary reuse | wrist reuse |
|---|---|---:|---:|---:|---:|---:|
| Official VLA-Cache | full suite | 30/30 | 3/3 | 207.44 | 32.59% | 33.79% |
| GeoReuse KV pruning-aware | full suite | 27/30 | 0/3 | 213.60 | 30.90% | 13.40% |
| Transport dynamic wrist-risk | full suite | 30/30 | 3/3 | 217.79 | 30.91% | 32.33% |
| KV dynamic wrist-risk | task 9 only | 3/3 | 3/3 | 220.49 | 30.64% | 34.18% |
| KV dynamic wrist-risk | full suite | 30/30 | 3/3 | 187.55 | 30.84% | 32.43% |

## Risk And KV Evidence

| run | wrist records | GeoReuse wrist queries | fallback wrist queries | within thresholds | low valid correspondence | high reuse | high transport | target collision | high displacement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KV task-9 probe | 45 | 0 | 45 | 0 | 18 | 21 | 15 | 12 | 6 |
| KV full suite | 375 | 21 | 354 | 21 | 159 | 123 | 90 | 93 | 57 |

KV transport trace for the full-suite run:

- KV transport records: `21`.
- Mean requested/applied moves per KV transport: `25.86` / `25.86`.
- Applied move range: `17` to `38`.
- Start layer: `2`; copied layers: `30`.
- Mean cache sequence length: `602.00`.

## Interpretation

- Original GeoReuse KV pruning-aware reached `27/30` and failed task `9`.
- KV dynamic wrist-risk recovered task `9` to `3/3`.
- KV dynamic wrist-risk recovered full LIBERO-Spatial to `30/30`.
- The full-suite run allowed `21/375` wrist records through GeoReuse, and those produced `21` explicit KV transport trace records.
- This is stronger than the transport-target-only result because it proves the dynamic policy also works when source-to-target KV/cache-state relocation is active.
- Timing remains instrumented and should not be treated as the final optimized speed claim.

## Next Step

Profile and optimize the dynamic-risk path with reduced tracing and production-oriented timing before making final latency claims.
