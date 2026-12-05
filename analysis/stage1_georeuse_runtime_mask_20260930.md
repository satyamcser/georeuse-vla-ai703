# Stage 1 Runtime: GeoReuse Same-Token Cache Filter

This report records the first GeoReuse runtime intervention inside the OpenVLA-OFT / VLA-Cache path.

The intervention is intentionally conservative: after official VLA-Cache selects post-attention reusable tokens, calibrated same-frame geometry filters that list and allows only `SAME_TOKEN_REUSE` tokens through. Wrist-stream transport candidates are traced, but transported KV/cache injection is not enabled yet.

Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.

## End-to-End Smoke Comparison

| method | success | avg step ms | control Hz | primary reuse reported | wrist reuse reported |
|---|---:|---:|---:|---:|---:|
| official VLA-Cache | 1/1 | 363.38 | 22.02 | 31.71% | 32.60% |
| GeoReuse same-token filter | 1/1 | 310.45 | 25.77 | 29.97% | 0.75% |

Timing is smoke-level only: the two one-trial runs prove the runtime bridge works, but they are not enough for a final speedup claim.

## Geometry Trace During GeoReuse Runtime

| stream | calls | post-attention candidates | same-token kept | transport candidates traced | recompute | same-token-safe reuse_% | transport demand_% | recompute_% | moved token_% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | 10 | 87.40 | 84.40 | 0.00 | 3.00 | 96.57% | 0.00% | 3.40% | 0.00% |
| wrist | 10 | 89.30 | 2.10 | 39.00 | 48.20 | 2.35% | 43.34% | 54.51% | 96.18% |

## Reading

- The runtime bridge is real: the filtered token ids are what enter `self.config.reusable_patches` in the OpenVLA-OFT cache path.
- Primary reuse remains close to official VLA-Cache because primary same-frame geometry is mostly same-token stable.
- Wrist reuse drops from `32.60%` in official VLA-Cache to `0.75%` under the same-token GeoReuse filter, which is exactly the conservative behavior expected before transported KV/cache injection exists.
- The trace still shows substantial wrist transport opportunity: in the GeoReuse-filtered run, wrist has `39.00` transported candidates per cached query on average, but those are not reused yet.
- Next Stage 1 work is transported-cache injection, so wrist candidates that geometry moves to new token positions can become useful speedup instead of being conservatively recomputed.

## Artifacts

- official run: `artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe`
- GeoReuse run: `artifacts/remote/stage1-georeuse-runtime-mask/with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930`
- machine-readable summary: `analysis/stage1_georeuse_runtime_mask_20260930.json`
- visual summary: `artifacts/visual_proofs/stage1_georeuse_runtime_mask_20260930.svg`
