# georeuse

The GeoReuse-VLA Python package.

- `geometry/`: back-projection, re-projection and per-token correspondence from metric depth and camera pose.
- `cache/`, `transport/`: cache bookkeeping and byte-exact KV transport (gather-then-scatter) to new token positions.
- `coherence/`: cache-epoch frame contract that binds geometry to the cached frame.
- `policy/`, `adapters/`: integration with OpenVLA-OFT and VLA-Cache.
- `runtime/`, `profiling/`, `logging/`, `experiments/`: run control, timing and structured logs.
- `types.py`: shared data types.
