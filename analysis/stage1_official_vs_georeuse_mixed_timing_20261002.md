# Stage 1 Official VLA-Cache vs GeoReuse Mixed Timing

Date: 2026-10-02

## Scope

- Suite: LIBERO-Spatial.
- Tasks: `0, 1, 2, 9`; seeds `7, 11, 13`; one trial per task/seed.
- Official baseline: `georeuse-cache-mode off`, official VLA-Cache enabled, trace detail disabled.
- GeoReuse: `kv-transport-inline-filter-dynamic-wrist-risk`, correspondence-optimized profile.
- Official run: `143.248.201.62`, physical GPU `6`.
- GeoReuse run: `143.248.201.62`, physical GPU `7`.
- No GPU training was launched; no other users' processes were killed, stopped, or modified.

## Result

| metric | official VLA-Cache | GeoReuse KV dynamic-risk | delta |
|---|---:|---:|---:|
| success | 12/12 | 12/12 | 0 |
| mean step ms, all episodes | 251.94 | 243.87 | -8.07 ms (-3.2%) |
| mean step ms, excluding task 0 | 191.12 | 180.16 | -10.96 ms (-5.7%) |
| primary reuse | 31.93% | 30.65% | -1.28 pp |
| wrist reuse | 33.52% | 32.18% | -1.35 pp |

Task breakdown:

| task | official mean step ms | GeoReuse mean step ms | success official / GeoReuse |
|---:|---:|---:|---:|
| 0 | 434.40 | 434.99 | 3/3 / 3/3 |
| 1 | 225.40 | 201.73 | 3/3 / 3/3 |
| 2 | 159.42 | 168.40 | 3/3 / 3/3 |
| 9 | 188.55 | 170.35 | 3/3 / 3/3 |

## GeoReuse Overhead Context

- Correspondence bucket: `1.50` -> `0.77 ms/query` versus the previous batched-capture profile.
- Geometry join bucket: `2.07 ms/query` in the correspondence-optimized profile.
- Before-get-action GeoReuse measured overhead: `6.89 ms/query`.

## Interpretation

- This is promising: GeoReuse matched official VLA-Cache success at `12/12` and was slightly lower in this short timing profile.
- The stricter steady-state view excluding task 0 is also lower for GeoReuse in this run.
- This is not yet a final latency claim because official and GeoReuse used separate physical GPUs and the host was shared.
- Next, rerun GeoReuse after the action-count cache optimization, then do a stricter paired timing protocol on the same selected GPU/window.
