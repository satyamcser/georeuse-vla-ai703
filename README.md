# GeoReuse-VLA: geometry-addressed KV-cache reuse for vision-language-action inference

**Satyam Mishra** · Instructor (Lecturer): **Prof. Dr. Sehoon Kim (김세훈)**
Course: AI.70300 Systems and Applications of Artificial Intelligence and Machine Learning, Fall 2026, **KAIST**

**Project page: https://satyamcser.github.io/georeuse-vla-results/**

> Geometry detects stale cache reuse precisely, but on LIBERO-Spatial stale reuse never cost success and there were only milliseconds to save, so geometry-aware reuse did not pay off.

Geometry-addressed, position-transportable neural caching for efficient Vision-Language-Action inference.

## Status (December 2026)

Project complete. Final presentation given on 7 December 2026; final report due 19 December 2026 via KLMS. Experiment code, run scripts and result files are on branch `dec7-prep`.

**Links:** [Project page](https://satyamcser.github.io/georeuse-vla-results/) · [Technical report (PDF)](https://satyamcser.github.io/georeuse-vla-results/assets/pdf/GeoReuse_VLA_Report.pdf) · [Slides (PDF)](https://satyamcser.github.io/georeuse-vla-results/assets/pdf/GeoReuse_VLA_Deck.pdf)

## Results at a glance (OpenVLA-OFT 7B + VLA-Cache, LIBERO-Spatial)

| Metric | Value | Meaning |
| --- | :---: | --- |
| Stale reuse after a camera shift | **62–100%** | of VLA-Cache's reused head-camera tokens are geometry-unsafe after a 3 cm to 20 cm shift (0% without a shift) |
| GeoReuse vs VLA-Cache | **+12.6 ms** | per query, live run on a loaded host |
| VLA-Cache vs full inference | **−3.3 ms** | all the room there was to save (2% of 163 ms) |
| Task success | **72/72** | distinct episodes, every arm, up to 20 cm and 10° yaw |

## Motivation

A VLA policy such as OpenVLA-OFT encodes two camera images into 512 visual tokens at every query and runs a 7B decoder over them. The head camera barely changes between queries, so token caching (VLA-Cache) reuses the keys and values of patches that look unchanged. But reuse is keyed by **pixel position**: when a camera moves, the same pixel shows a different surface. The wrist camera moves every query.

![Head and wrist views at queries 0, 4 and 8](docs/img/motivation_cameras.png)

## Method

GeoReuse keys reuse by the 3D surface a token shows. Per query it captures RGB, metric depth, intrinsics and pose, back-projects to 3D, re-projects into the cached camera and maps onto the 16×16 token grid. A token is **reused in place** if depth agrees within 3 cm, its cached KV is **transported** if its surface moved to another token, and it is **recomputed** otherwise. A wrist guard falls back to plain VLA-Cache when the wrist view changes too much, and geometry is bound to the cache epoch.

![GeoReuse pipeline per query](docs/img/fig_architecture.png)

<p align="center"><img src="docs/img/geometry_decision_wrist.png" width="420" alt="Per-token decision on one wrist query"></p>

## Q1 Validity: geometry detects stale reuse

| Camera change | Head-camera reuse unsafe | Success (all arms) |
| --- | ---: | :---: |
| No shift | 0/1236 (0%) | 12/12 |
| 3 cm | 816/1308 (62.4%) | 12/12 |
| 5 cm | 840/1290 (65.1%) | 12/12 |
| 10 cm | 1149/1149 (100%) | 12/12 |
| 20 cm | 1158/1158 (100%) | 12/12 |
| Yaw 10° | 939/939 (100%) | 12/12 |

![Camera-shift sweep](docs/img/fig_sweep.png)

## Q2 Reuse quality: freshness at equal budget

At VLA-Cache's exact reuse count, preferring fresher cache entries lowered value error by 30.2% and key error by 31.2% (one episode, offline).

![Freshness ranking](docs/img/fig_freshness.png)

## Q3 Cost: the geometry does not pay for itself

| Arm | Mean latency | p95 | Success |
| --- | ---: | ---: | :---: |
| Full inference | 163.1 ms | 175 ms | 24/24 |
| VLA-Cache | 159.8 ms | 179 ms | 24/24 |
| GeoReuse | 172.5 ms | 191 ms | 24/24 |

![Live three-arm latency](docs/img/fig_taskc_latency.png)

CPU-side frame capture (3.85 ms) and the geometry join (2.04 ms) cost more than the 3.3 ms that caching saves.

![Overhead breakdown](docs/img/fig_overhead.png)

## Q4 Outcomes: stale reuse never cost success

Every arm succeeded in all 72 distinct episodes of the camera-shift sweep, including rollouts where 100% of reused head-camera tokens were geometry-unsafe.

![Recorded rollouts: no shift, 20 cm, 10° yaw](docs/img/shift_rollouts_poster.png)

## Claims versus evidence

| Claim | Status | Evidence |
| --- | --- | --- |
| Per-token validity from depth and pose | ✅ Shown | Flags 62–100% of reuse after a shift, 0% without |
| KV transport to new positions | 🟡 Partly | Byte-exact, 2.82× faster copy; no RoPE re-rotation |
| Cache-epoch frame contract | ✅ Shown | Explains a reported 4.4% unsafe share as a frame-bookkeeping bug |
| Freshness at equal budget | 🟡 Partly | −30% value error; one episode, offline |
| Faster than VLA-Cache | ❌ Not shown | +12.6 ms (loaded host), +2.39 ms (idle) |
| Higher success under camera motion | ❌ Not shown | 100% in every arm |

**Caveats:** seeds 7/11/13 replay byte-identical rollouts, so each arm and condition has 4 distinct episodes. Live timings are engineering runs on a loaded host, not certification.

## Repository

### Canonical documents

- `GeoReuse-VLA_Final_Research_Specification.md`: immutable original research specification.
- `GeoReuse-VLA_Working_Implementation_Specification.md`: living implementation and experiment plan.
- `context.md`: durable project state for resumed work.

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
