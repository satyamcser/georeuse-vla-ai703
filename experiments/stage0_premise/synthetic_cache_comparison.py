#!/usr/bin/env python
"""Run the Stage 0 synthetic cache-policy comparison."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from georeuse.experiments.stage0_synthetic import (
    SyntheticCacheComparisonConfig,
    run_synthetic_cache_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Root directory for run outputs",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional deterministic run id")
    parser.add_argument("--camera-shift-x-m", type=float, default=0.5)
    parser.add_argument("--voxel-size-m", type=float, default=0.125)
    parser.add_argument("--grid-rows", type=int, default=4)
    parser.add_argument("--grid-cols", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SyntheticCacheComparisonConfig(
        target_camera_shift_x_m=args.camera_shift_x_m,
        voxel_size_m=args.voxel_size_m,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
    )
    result = run_synthetic_cache_comparison(
        config,
        run_root=args.run_root,
        run_id=args.run_id,
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
