# Stage 1 Diagnostic: VLA-Cache Attention-Filtered Selection Trace

This report instruments the official VLA-Cache `task_relevant_selection` path during a real OpenVLA-OFT LIBERO rollout.

Scope: one short non-training with-cache rollout on LIBERO-Spatial task `0`, seed `7`, one trial. It traces post-attention filtering only; it does not yet apply GeoReuse cache transport inside the model runtime.

Local artifact root: `artifacts/remote/stage1-vla-cache-attention-trace/with-cache-tasks-0-trials-1-seed-7-20260929Tstage1`
Trace JSONL: `artifacts/remote/stage1-vla-cache-attention-trace/with-cache-tasks-0-trials-1-seed-7-20260929Tstage1/vla_cache_selection_trace.jsonl`

| stream | calls | static candidates | attention top-k | overlap | remaining after attention | remaining/static_% | min-max remaining/static_% |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary | 9 | 150.00 | 100.00 | 60.89 | 89.11 | 59.41 | 52.00-66.67 |
| wrist | 9 | 150.00 | 100.00 | 55.56 | 94.44 | 62.96 | 56.67-74.00 |

## Reading

- The tracer captured `18` selection calls: `9` primary and `9` wrist.
- The official visual-static selector supplied `150` static candidates per stream per cached query.
- Attention filtering removed task-relevant overlaps and left about `89.11` primary tokens and `94.44` wrist tokens per cached query.
- This matches the upstream aggregate reuse ratios: roughly `31.33%` primary and `33.20%` wrist over the rollout.
- Next Stage 1 work: join these attention-filtered token ids with geometry correspondence so GeoReuse can decide keep, transport, or recompute after the same filtering stage.

Machine-readable summary: `analysis/stage1_vla_cache_attention_trace_20260929.json`
Visual summary: `artifacts/visual_proofs/stage1_vla_cache_attention_trace_20260929.svg`
