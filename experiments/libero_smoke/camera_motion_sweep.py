#!/usr/bin/env python
"""Run a non-training LIBERO camera-motion correspondence sweep."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from georeuse.experiments.libero_correspondence import (
    LiberoCameraMotionSweepConfig,
    run_libero_camera_motion_sweep,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--camera-name", type=str, default="agentview")
    parser.add_argument("--camera-height", type=int, default=128)
    parser.add_argument("--camera-width", type=int, default=128)
    parser.add_argument("--no-op-steps", type=int, default=3)
    parser.add_argument("--token-grid-rows", type=int, default=16)
    parser.add_argument("--token-grid-cols", type=int, default=16)
    parser.add_argument(
        "--camera-shift-x-m",
        type=float,
        action="append",
        default=None,
        help="Camera x translation to evaluate. May be passed more than once.",
    )
    parser.add_argument("--camera-shift-y-m", type=float, default=0.0)
    parser.add_argument("--camera-shift-z-m", type=float, default=0.0)
    parser.add_argument("--target-depth-tolerance-m", type=float, default=0.03)
    parser.add_argument("--egl-vendor-json", type=str, default=None)
    parser.add_argument("--cuda-visible-devices", type=str, default=None)
    parser.add_argument("--mujoco-egl-device-id", type=str, default=None)
    parser.add_argument("--libero-config-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_shift_x_m = (
        tuple(args.camera_shift_x_m)
        if args.camera_shift_x_m is not None
        else (0.0, 0.01, 0.03, 0.05)
    )
    config = LiberoCameraMotionSweepConfig(
        suite=args.suite,
        task_id=args.task_id,
        camera_name=args.camera_name,
        camera_height=args.camera_height,
        camera_width=args.camera_width,
        no_op_steps=args.no_op_steps,
        token_grid_rows=args.token_grid_rows,
        token_grid_cols=args.token_grid_cols,
        camera_shift_x_m=camera_shift_x_m,
        camera_shift_y_m=args.camera_shift_y_m,
        camera_shift_z_m=args.camera_shift_z_m,
        target_depth_tolerance_m=args.target_depth_tolerance_m,
        egl_vendor_json=args.egl_vendor_json,
        cuda_visible_devices=args.cuda_visible_devices,
        mujoco_egl_device_id=args.mujoco_egl_device_id,
        libero_config_path=args.libero_config_path,
    )
    result = run_libero_camera_motion_sweep(
        config,
        run_root=args.run_root,
        run_id=args.run_id,
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
