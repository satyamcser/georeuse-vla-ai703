# GeoReuse-VLA

Geometry-addressed, position-transportable neural caching for efficient Vision-Language-Action inference.

## Canonical documents

- `GeoReuse-VLA_Final_Research_Specification.md`: immutable original research specification.
- `GeoReuse-VLA_Working_Implementation_Specification.md`: living implementation and experiment plan.
- `context.md`: durable project state for resumed work.

## Status (December 2026)

Project complete for KAIST AI.70300 (Systems and Applications of AI and ML, Fall 2026; instructor Prof. Dr. Sehoon Kim). Final presentation given on 7 December 2026; final report due 19 December 2026 via KLMS.

- Results page: https://satyamcser.github.io/georeuse-vla-results/
- Experiment code, run scripts and result files: branch `dec7-prep`.

### Key results (OpenVLA-OFT 7B + VLA-Cache, LIBERO-Spatial)

| Question | Result |
| --- | --- |
| Validity | After a one-time agentview shift, 62.4% (3 cm), 65.1% (5 cm) and 100% (10 cm, 20 cm, 10° yaw) of VLA-Cache's reused head-camera tokens are geometry-unsafe; 0% without a shift. |
| Reuse quality | Freshness ranking at VLA-Cache's exact reuse count lowers value error by 30.2% (one episode, offline). |
| Cost | Live 3-arm run: full 163.1 ms, VLA-Cache 159.8 ms, GeoReuse 172.5 ms per query (paired GeoReuse − VLA-Cache +12.6 ms, loaded host). CPU-side capture (3.85 ms) and geometry join (2.04 ms) exceed the 3.3 ms that caching saves. |
| Outcomes | All arms succeeded in all 72 distinct episodes of the camera-shift sweep; stale reuse never cost success. |

Caveat: seeds 7/11/13 replay byte-identical rollouts, so each arm and condition has 4 distinct episodes.

The local foundation and server setup below are kept for reproducibility.

The local workstation is the control, development, and analysis workspace. Authoritative model inference, simulation rollouts, profiling, and final experiments run on the lab GPU server.

## Local setup

```bash
conda env create -f envs/georeuse-core.yml
conda activate georeuse-core
python -m pip install -e '.[dev]'
python scripts/doctor.py --output artifacts/local-doctor.json
pytest
```

Do not install OpenVLA-OFT, OpenPI, GR00T, LIBERO, SimplerEnv, and RoboTwin into one environment. Their pinned environments remain isolated and communicate through adapters or policy-server boundaries.

## Server setup

From a local terminal inside VS Code, run:

```bash
./scripts/setup_gpu_server.sh
```

Enter the server password only in that terminal prompt. The script creates the remote layout, synchronizes source, inventories the server, downloads the machine-readable inventory, and closes its temporary SSH control connection.

The server layout and authentication checklist are documented in `infra/REMOTE_SETUP.md`.
