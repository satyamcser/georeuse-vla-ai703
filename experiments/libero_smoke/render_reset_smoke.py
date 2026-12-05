#!/usr/bin/env python
"""Run a tiny LIBERO reset/render smoke test."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from georeuse.experiments.libero_smoke import (
    LiberoRenderSmokeConfig,
    run_libero_render_smoke,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument(
        "--camera-name",
        dest="camera_names",
        action="append",
        default=None,
        help="Camera to render and calibrate. May be passed more than once.",
    )
    parser.add_argument("--camera-height", type=int, default=128)
    parser.add_argument("--camera-width", type=int, default=128)
    parser.add_argument("--no-op-steps", type=int, default=3)
    parser.add_argument("--egl-vendor-json", type=str, default=None)
    parser.add_argument("--cuda-visible-devices", type=str, default=None)
    parser.add_argument("--mujoco-egl-device-id", type=str, default=None)
    parser.add_argument("--libero-config-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_names = (
        tuple(args.camera_names)
        if args.camera_names
        else ("agentview", "robot0_eye_in_hand")
    )
    config = LiberoRenderSmokeConfig(
        suite=args.suite,
        task_id=args.task_id,
        camera_names=camera_names,
        camera_height=args.camera_height,
        camera_width=args.camera_width,
        no_op_steps=args.no_op_steps,
        egl_vendor_json=args.egl_vendor_json,
        cuda_visible_devices=args.cuda_visible_devices,
        mujoco_egl_device_id=args.mujoco_egl_device_id,
        libero_config_path=args.libero_config_path,
    )
    result = run_libero_render_smoke(config, run_root=args.run_root, run_id=args.run_id)
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
