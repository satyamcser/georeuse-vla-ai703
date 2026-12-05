# Stage 1 Diagnostic: KV Trace Detail

This diagnostic compares inline KV transport with full move-list JSON tracing against summary-only KV tracing.

Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.

| mode | success | avg step ms | control Hz | primary reuse | wrist reuse | full move lists | mean applied moves |
|---|---:|---:|---:|---:|---:|---:|---:|
| inline full trace | 1/1 | 402.65 | 19.87 | 29.96% | 11.21% | yes | 29.67 |
| inline summary trace | 1/1 | 659.89 | 12.12 | 29.96% | 11.21% | no | 29.67 |

## Reading

- Summary-only trace removed per-move lists from `vla_cache_kv_transport_trace.jsonl`, but the one-trial step time increased by `257.24 ms`.
- Success/reuse behavior is unchanged: both runs report primary `29.96%`, wrist `11.21%`, and apply `29.67` KV moves/query.
- Conclusion: move-list JSON serialization is not the dominant bottleneck in this smoke evidence. The next optimization target remains layer-wise cache copy/synchronization and Python wrapping.
- Timing remains one-trial smoke evidence, not a final performance claim.

## Artifacts

- full-trace inline run: `artifacts/remote/stage1-georeuse-kv-transport-inline-filter/with-georeuse-kv-transport-inline-filter-tasks-0-trials-1-seed-7-20260930`
- summary-trace inline run: `artifacts/remote/stage1-georeuse-kv-transport-inline-summary-trace/with-georeuse-kv-transport-inline-summary-trace-tasks-0-trials-1-seed-7-20260930`
- machine-readable summary: `analysis/stage1_georeuse_kv_trace_detail_diagnostic_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_kv_trace_detail_diagnostic_20260930.svg`
