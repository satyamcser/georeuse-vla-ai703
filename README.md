# GeoReuse-VLA

Geometry-addressed, position-transportable neural caching for efficient Vision-Language-Action inference.

## Canonical documents

- `GeoReuse-VLA_Final_Research_Specification.md`: immutable original research specification.
- `GeoReuse-VLA_Working_Implementation_Specification.md`: living implementation and experiment plan.
- `context.md`: durable project state for resumed work.

## Current phase

Phase 0A: local foundation and reproducible server setup.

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
