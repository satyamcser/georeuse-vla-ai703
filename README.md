# GeoReuse-VLA: geometry-addressed KV-cache reuse for vision-language-action inference

**Satyam Mishra** · Instructor (Lecturer): **Prof. Dr. Sehoon Kim (김세훈)**
Course: AI.70300 Systems and Applications of Artificial Intelligence and Machine Learning, Fall 2026, **KAIST**

**Project page: https://satyamcser.github.io/georeuse-vla-results/**

> Geometry detects stale cache reuse precisely, but on LIBERO-Spatial stale reuse never cost success and there were only milliseconds to save, so geometry-aware reuse did not pay off.

Geometry-addressed, position-transportable neural caching for efficient Vision-Language-Action inference.

## Canonical documents

- `GeoReuse-VLA_Final_Research_Specification.md`: immutable original research specification.
- `GeoReuse-VLA_Working_Implementation_Specification.md`: living implementation and experiment plan.
- `context.md`: durable project state for resumed work.

## Status (December 2026)

Project complete. Final presentation given on 7 December 2026; final report due 19 December 2026 via KLMS. Experiment code, run scripts and result files are on branch `dec7-prep`.

## Results at a glance (OpenVLA-OFT 7B + VLA-Cache, LIBERO-Spatial)

| | |
| --- | --- |
| **62–100%** | of VLA-Cache's reused head-camera tokens are geometry-unsafe after a 3 cm to 20 cm camera shift (0% without a shift) |
| **+12.6 ms** | GeoReuse vs VLA-Cache per query, live (loaded host) |
| **−3.3 ms** | VLA-Cache vs full inference: all the room there was |
| **72/72** | distinct episodes succeeded, every arm, up to 20 cm and 10° yaw |

Caveat: seeds 7/11/13 replay byte-identical rollouts, so each arm and condition has 4 distinct episodes. Live timings are engineering runs on a loaded host, not certification.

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
