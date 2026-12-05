"""Compare step-returned camera observations against forced refresh in pinned LIBERO."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np


def require_idle_gpu() -> str:
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selected.isdigit():
        raise ValueError("Select exactly one physical GPU via CUDA_VISIBLE_DEVICES")
    table = subprocess.check_output([
        "nvidia-smi", "-i", selected,
        "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    uuid, free, utilization = next(csv.reader(table.splitlines(), skipinitialspace=True))
    if int(free) < 23000 or int(utilization) > 5:
        raise RuntimeError("GPU memory/utilization gate failed")
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    if any(row and row[0] == uuid for row in csv.reader(apps.splitlines(), skipinitialspace=True)):
        raise RuntimeError("Selected GPU has a compute occupant")
    if os.getloadavg()[0] > (os.cpu_count() or 1) * 0.75:
        raise RuntimeError("CPU load gate failed")
    return uuid


def probe_task(suite, task_id: int, steps: int) -> list[dict]:
    from libero.libero.envs import OffScreenRenderEnv

    cameras = ("agentview", "robot0_eye_in_hand")
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(task_id),
        camera_names=list(cameras), camera_heights=256, camera_widths=256,
        camera_depths=True,
    )
    records = []
    previous = {}
    try:
        env.seed(0)
        env.reset()
        observation = env.set_init_state(suite.get_task_init_states(task_id)[0])
        for _ in range(10):
            observation, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        for step in range(steps):
            # Copy before refresh so in-place sensor buffer updates cannot hide differences.
            before = {
                f"{camera}_{suffix}": np.asarray(observation[f"{camera}_{suffix}"]).copy()
                for camera in cameras for suffix in ("image", "depth")
            }
            sim_time = float(env.sim.data.time)
            started = time.perf_counter_ns()
            refreshed = env.env._get_observations(force_update=True)
            refresh_ms = (time.perf_counter_ns() - started) / 1e6
            for camera in cameras:
                rgb = before[f"{camera}_image"]
                depth = before[f"{camera}_depth"]
                fresh_rgb = np.asarray(refreshed[f"{camera}_image"])
                fresh_depth = np.asarray(refreshed[f"{camera}_depth"])
                records.append({
                    "task_id": task_id, "step": step, "camera": camera,
                    "rgb_equal": bool(np.array_equal(rgb, fresh_rgb)),
                    "depth_equal": bool(np.array_equal(depth, fresh_depth)),
                    "depth_max_abs_delta": float(np.max(np.abs(depth - fresh_depth))),
                    "sim_time_unchanged": sim_time == float(env.sim.data.time),
                    "rgb_changed_since_previous": (
                        camera in previous and not np.array_equal(previous[camera], rgb)
                    ),
                    "refresh_ms_both_cameras": refresh_ms,
                })
                previous[camera] = rgb
            action = [0.05 * np.cos(step / 4), 0.05 * np.sin(step / 4),
                      0.02, 0.0, 0.0, 0.0, -1.0]
            observation, _, done, _ = env.step(action)
            if done:
                break
    finally:
        env.close()
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    root = Path("/rhome/satyam/projects/georeuse-vla").resolve()
    if not args.run_dir.resolve().is_relative_to(root / "runs"):
        raise ValueError("Probe output must be inside the remote project runs directory")
    if args.steps < 2 or args.steps > 100:
        raise ValueError("steps must be in [2, 100]")
    gpu_uuid = require_idle_gpu()
    args.run_dir.mkdir(parents=False, exist_ok=False)
    payload = {
        "complete": False, "gpu_uuid": gpu_uuid,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tasks": [0, 1, 2, 9], "steps_per_task_limit": args.steps,
        "scope": "Simulator camera freshness/equivalence only; no policy or task-quality claim.",
    }
    started = time.monotonic()
    try:
        from libero.libero import benchmark

        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        rows = [row for task in payload["tasks"] for row in probe_task(suite, task, args.steps)]
        equivalent = bool(rows) and all(
            row["rgb_equal"] and row["depth_equal"] and row["sim_time_unchanged"]
            for row in rows
        )
        motion_observed = {
            camera: any(row["rgb_changed_since_previous"] for row in rows
                        if row["camera"] == camera)
            for camera in ("agentview", "robot0_eye_in_hand")
        }
        payload.update({
            "complete": True, "equivalent": equivalent, "rows": rows,
            "motion_observed": motion_observed,
            "mean_refresh_ms": float(np.mean([
                row["refresh_ms_both_cameras"] for row in rows if row["camera"] == "agentview"
            ])),
        })
    except Exception as error:
        payload["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        payload["elapsed_s"] = time.monotonic() - started
        (args.run_dir / "result.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))
    return 0 if equivalent and all(motion_observed.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
