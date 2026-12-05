# Stage 1 Direct Trace: Same-Frame Geometry Join

This report is the first direct same-frame Stage 1 measurement: VLA-Cache post-attention token ids are joined with calibrated RGB-D/camera-pose geometry captured at the same cached-query points during a real OpenVLA-OFT rollout.

Run: LIBERO-Spatial task `0`, seed `7`, one trial, official VLA-Cache enabled. No GPU training was launched.

Artifact root: `artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe`
Geometry trace: `artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe/vla_cache_same_frame_geometry_trace.jsonl`

| stream | calls | post-attention candidates | GeoReuse keep_% | transport_% | recompute_% | same-token kept | transported | recompute | valid correspondence_% | moved token_% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | 10 | 89.30 | 95.73 | 0.00 | 4.27 | 85.40 | 0.00 | 3.90 | 93.87 | 0.00 |
| wrist | 10 | 91.80 | 51.05 | 49.28 | 48.95 | 1.80 | 45.50 | 44.50 | 58.20 | 96.41 |

## Reading

- Primary `agentview` is mostly stable between cached-query points in this rollout: GeoReuse keeps `95.73%` of post-attention candidates and transports `0.00%`.
- Wrist camera motion is much more severe: GeoReuse keeps `51.05%`, transports `49.28%`, and recomputes `48.95%` of post-attention candidates.
- This is the direct same-frame evidence the projection lacked: geometry transport is not hypothetical for wrist-stream VLA-Cache tokens in a real rollout.
- Next Stage 1 work is to apply accepted/transported candidates inside the OpenVLA-OFT cache path and compare actions/timing against official VLA-Cache.

Machine-readable summary: `analysis/stage1_same_frame_geometry_trace_20260930.json`
Visual summary: `artifacts/visual_proofs/stage1_same_frame_geometry_trace_20260930.svg`
