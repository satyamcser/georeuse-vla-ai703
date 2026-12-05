#!/usr/bin/env python
"""Probe official VLA-Cache static patch selection on LIBERO camera shifts."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from georeuse.experiments.libero_correspondence import (
    _capture_calibrated_frame,
    _correspondence_payload,
    summarize_token_correspondence,
)
from georeuse.experiments.libero_smoke import LiberoRenderSmokeConfig, _apply_render_environment
from georeuse.experiments.vla_cache_static_probe import summarize_static_patch_alignment
from georeuse.geometry import correspond_tokens
from georeuse.logging import MetricRecord, RunArtifactWriter
from georeuse.transport import static_patch_georeuse_plan
from georeuse.types import TokenGrid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--openvla-oft-dir", type=Path, required=True)
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--camera-name", type=str, default="agentview")
    parser.add_argument("--camera-height", type=int, default=128)
    parser.add_argument("--camera-width", type=int, default=128)
    parser.add_argument("--no-op-steps", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--token-grid-rows", type=int, default=16)
    parser.add_argument("--token-grid-cols", type=int, default=16)
    parser.add_argument("--camera-shift-x-m", type=float, action="append", default=None)
    parser.add_argument("--target-depth-tolerance-m", type=float, default=0.03)
    parser.add_argument("--top-k", type=int, default=150)
    parser.add_argument("--sim-threshold", type=float, default=0.996)
    parser.add_argument("--egl-vendor-json", type=str, default=None)
    parser.add_argument("--cuda-visible-devices", type=str, default=None)
    parser.add_argument("--mujoco-egl-device-id", type=str, default=None)
    parser.add_argument("--libero-config-path", type=str, default=None)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shift_x_values = (
        tuple(args.camera_shift_x_m)
        if args.camera_shift_x_m is not None
        else (0.0, 0.01, 0.03, 0.05)
    )
    config = {
        "suite": args.suite,
        "task_id": args.task_id,
        "camera_name": args.camera_name,
        "camera_height": args.camera_height,
        "camera_width": args.camera_width,
        "no_op_steps": args.no_op_steps,
        "action_dim": args.action_dim,
        "token_grid_rows": args.token_grid_rows,
        "token_grid_cols": args.token_grid_cols,
        "camera_shift_x_m": shift_x_values,
        "target_depth_tolerance_m": args.target_depth_tolerance_m,
        "top_k": args.top_k,
        "sim_threshold": args.sim_threshold,
        "openvla_oft_dir": str(args.openvla_oft_dir),
    }

    _apply_render_environment(
        LiberoRenderSmokeConfig(
            egl_vendor_json=args.egl_vendor_json,
            cuda_visible_devices=args.cuda_visible_devices,
            mujoco_egl_device_id=args.mujoco_egl_device_id,
            libero_config_path=args.libero_config_path,
        )
    )
    openvla_dir = args.openvla_oft_dir.resolve()
    sys.path.insert(0, str(openvla_dir))
    vla_cache_utils = importlib.import_module("experiments.robot.vla_cache_utils")
    openvla_utils = importlib.import_module("experiments.robot.openvla_utils")

    writer = RunArtifactWriter(
        run_root=args.run_root,
        experiment="libero-vla-cache-static-patch-probe",
        run_id=args.run_id,
        config=config,
        metadata={
            "runner": "experiments.libero_smoke.vla_cache_static_patch_probe",
            "vla_cache_static_selector": "experiments.robot.vla_cache_utils.find_static_patches",
        },
    )
    writer.start()
    rows = _run_probe(args, shift_x_values, writer, vla_cache_utils, openvla_utils)
    writer.write_artifact_json("rows.json", rows)
    writer.write_artifact_json(
        "summary.json",
        {"config": config, "row_count": len(rows), "rows": rows},
    )
    for row in rows:
        split = f"x={row['camera_shift_m'][0]:.4f}"
        writer.append_metric(
            MetricRecord(
                step=int(row["sweep_index"]),
                name="official_static_patch_rate",
                value=float(row["static_summary"]["selected_static_rate"]),
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=int(row["sweep_index"]),
                name="selected_same_token_precision",
                value=float(row["static_summary"]["selected_same_token_precision"]),
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=int(row["sweep_index"]),
                name="selected_moved_or_invalid_rate",
                value=float(row["static_summary"]["selected_moved_or_invalid_rate"]),
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=int(row["sweep_index"]),
                name="georeuse_reuse_rate",
                value=float(row["georeuse_plan"]["reuse_rate"]),
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=int(row["sweep_index"]),
                name="georeuse_transport_rate",
                value=float(row["georeuse_plan"]["transport_rate"]),
                split=split,
            )
        )
    writer.finalize()
    print(json.dumps({"run_dir": str(writer.paths.root), "rows": rows}, indent=2, sort_keys=True))


def _run_probe(args, shift_x_values, writer, vla_cache_utils, openvla_utils) -> list[dict]:
    from libero.libero import benchmark  # type: ignore[import-not-found]
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
    from robosuite.utils.camera_utils import CameraMover  # type: ignore[import-not-found]

    benchmark_instance = benchmark.get_benchmark_dict()[args.suite]()
    task = benchmark_instance.get_task(args.task_id)
    bddl_file = benchmark_instance.get_task_bddl_file_path(args.task_id)
    init_states = benchmark_instance.get_task_init_states(args.task_id)
    grid = TokenGrid(
        rows=args.token_grid_rows,
        cols=args.token_grid_cols,
        image_height=args.camera_height,
        image_width=args.camera_width,
    )
    preprocess_cfg = SimpleNamespace(center_crop=True)
    rows: list[dict] = []

    for sweep_index, shift_x in enumerate(shift_x_values):
        env = None
        try:
            env = OffScreenRenderEnv(
                bddl_file_name=bddl_file,
                camera_names=[args.camera_name],
                camera_heights=args.camera_height,
                camera_widths=args.camera_width,
                camera_depths=True,
            )
            env.reset()
            env.set_init_state(init_states[0])
            for _ in range(args.no_op_steps):
                env.step([0.0] * args.action_dim)

            source_obs, source_calibration, source_frame = _capture_calibrated_frame(
                env,
                camera_name=args.camera_name,
                camera_height=args.camera_height,
                camera_width=args.camera_width,
                timestamp_s=float(args.no_op_steps),
            )
            mover = CameraMover(env.env, camera=args.camera_name)
            camera_pos, camera_quat = mover.get_camera_pose()
            moved_pos = np.asarray(camera_pos, dtype=np.float64) + np.asarray(
                (shift_x, 0.0, 0.0),
                dtype=np.float64,
            )
            mover.set_camera_pose(pos=moved_pos, quat=camera_quat)
            target_obs, target_calibration, target_frame = _capture_calibrated_frame(
                env,
                camera_name=args.camera_name,
                camera_height=args.camera_height,
                camera_width=args.camera_width,
                timestamp_s=float(args.no_op_steps),
            )
        finally:
            if env is not None:
                env.close()

        correspondence = correspond_tokens(
            source_frame,
            target_frame,
            grid,
            grid,
            target_depth_tolerance_m=args.target_depth_tolerance_m,
        )
        correspondence_summary = summarize_token_correspondence(correspondence)
        source_image = np.asarray(source_obs[f"{args.camera_name}_image"], dtype=np.uint8)
        target_image = np.asarray(target_obs[f"{args.camera_name}_image"], dtype=np.uint8)
        source_prepared, target_prepared = openvla_utils.prepare_images_for_vla(
            [source_image, target_image],
            preprocess_cfg,
        )
        static_patches = vla_cache_utils.find_static_patches(
            target_prepared,
            source_prepared,
            top_k=args.top_k,
            sim_threshold=args.sim_threshold,
        )
        static_summary = summarize_static_patch_alignment(
            selected_static_patches=static_patches,
            correspondence=correspondence,
        )
        georeuse_plan = static_patch_georeuse_plan(
            selected_static_patches=static_patches,
            correspondence=correspondence,
        )
        row = {
            "sweep_index": sweep_index,
            "camera_shift_m": [float(shift_x), 0.0, 0.0],
            "task_name": task.name,
            "language": task.language,
            "official_static_patch_ids": [int(idx) for idx in static_patches],
            "official_static_patch_count": len(static_patches),
            "correspondence_summary": asdict(correspondence_summary),
            "static_summary": asdict(static_summary),
            "georeuse_plan": _georeuse_plan_payload(georeuse_plan),
            "preprocessing": {
                "source_prepared_size": list(source_prepared.size),
                "target_prepared_size": list(target_prepared.size),
                "center_crop": True,
                "patch_size": 14,
                "patch_grid": [16, 16],
            },
        }
        writer.write_artifact_json(
            f"correspondence_shift_{sweep_index}.json",
            _correspondence_payload(correspondence),
        )
        if args.save_arrays:
            _write_arrays(writer, sweep_index, source_obs, target_obs, args.camera_name)
        rows.append(row)
    return rows


def _georeuse_plan_payload(plan) -> dict:
    return {
        "source_token_count": plan.source_token_count,
        "candidate_count": plan.candidate_count,
        "same_token_reuse_count": plan.same_token_reuse_count,
        "transported_token_count": plan.transported_token_count,
        "collision_recompute_count": plan.collision_recompute_count,
        "recompute_count": plan.recompute_count,
        "reusable_count": plan.reusable_count,
        "reuse_rate": plan.reuse_rate,
        "transport_rate": plan.transport_rate,
        "recompute_rate": plan.recompute_rate,
        "decisions": [asdict(decision) for decision in plan.decisions],
    }


def _write_arrays(writer, sweep_index: int, source_obs, target_obs, camera_name: str) -> None:
    for prefix, observation in (("source", source_obs), ("target", target_obs)):
        for suffix in ("image", "depth"):
            key = f"{camera_name}_{suffix}"
            np.save(
                writer.artifact_path(f"{prefix}_{key}_shift_{sweep_index}.npy"),
                np.asarray(observation[key]),
            )


if __name__ == "__main__":
    main()
