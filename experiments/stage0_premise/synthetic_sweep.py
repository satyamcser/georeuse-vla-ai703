#!/usr/bin/env python
"""Run the Stage 0 synthetic cache-policy sweep."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from georeuse.experiments.stage0_sweep import SyntheticSweepConfig, run_synthetic_sweep


def parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in value.split(",") if item)


def parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Root directory for run outputs",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional deterministic run id")
    parser.add_argument("--camera-shifts-x-m", type=parse_float_tuple, default="0.0,0.25,0.5")
    parser.add_argument("--voxel-sizes-m", type=parse_float_tuple, default="0.125,0.25")
    parser.add_argument("--plane-depths-m", type=parse_float_tuple, default="1.5,2.0")
    parser.add_argument("--grid-sizes", type=parse_int_tuple, default="4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SyntheticSweepConfig(
        camera_shifts_x_m=args.camera_shifts_x_m,
        voxel_sizes_m=args.voxel_sizes_m,
        plane_depths_m=args.plane_depths_m,
        grid_sizes=args.grid_sizes,
    )
    result = run_synthetic_sweep(config, run_root=args.run_root, run_id=args.run_id)
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
