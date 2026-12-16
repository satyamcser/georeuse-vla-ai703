# Environment policy

`georeuse-core.yml` is the local CPU-compatible development and analysis environment.

GPU/model environments are generated only after their repositories are pinned:

- `openvla-oft-libero`: exact VLA-Cache and OpenVLA-OFT requirements;
- `openpi-server`: exact official OpenPI lock;
- `gr00t-server`: official GR00T N1.7 Python 3.12/CUDA 12.8 lock;
- `libero-client`, `simpler-client`, `robotwin-client`: simulator-specific locks.

Never relax an upstream pin merely to combine environments. Record every resolved environment and upstream commit in `third_party/manifest.yaml` and the run manifest.

## Status (16 December 2026)

Project complete. Final results are summarised in the top-level `README.md` and on the project page: https://satyamcser.github.io/georeuse-vla-results/
