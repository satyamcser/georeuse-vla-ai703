#!/usr/bin/env python3
"""Kill-test capture: shift the agentview camera mid-episode and record VLA-Cache's reuse.

Wraps the existing subset evaluator (run_libero_subset_eval) without editing it.
After query K (default 1) of every episode, the agentview camera position is moved
along world x by --shift-m by editing the MuJoCo model camera position in place (no
environment reset). The next query therefore sees a shifted primary image while
VLA-Cache still holds the cache from the unshifted query. With
--vla-cache-geometry-trace (detail "summary"), the same-frame geometry tracer joins
VLA-Cache's final post-attention reused ids with geometry captured at both queries,
so the first shifted query directly measures how much of the final reuse is
geometry-unsafe. The episode then continues under the shifted camera, so task
success under the shift is recorded as well.

Optional: --yaw-deg rotates the camera about the world z axis (in place) at the same
moment, instead of or in addition to the translation. --query-timing-path records
CUDA-synchronized wall time of the outermost get_action (installed after model
initialization, so geometry and trace wrappers are inside the timed region).

Usage: run_libero_shift_capture.py --repo-root R --shift-m 0.03 --shift-log L.jsonl
       [--shift-after-query 1] [--yaw-deg 10] [--query-timing-path T.jsonl]
       <run_libero_subset_eval arguments>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path


def quat_mul(a, b):
    """Hamilton product of [w, x, y, z] quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def yaw_quat(deg):
    half = math.radians(deg) / 2.0
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--shift-m", type=float, required=True)
    parser.add_argument("--shift-after-query", type=int, default=1)
    parser.add_argument("--shift-log", type=Path, required=True)
    parser.add_argument("--camera-name", default="agentview")
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument("--query-timing-path", type=Path, default=None)
    parser.add_argument("--frames-dir", type=Path, default=None,
                        help="Save rollout frames as compressed .npz here instead of upstream's MP4 writer")
    args, rest = parser.parse_known_args()
    if "--vla-cache-geometry-trace" not in rest:
        parser.error("The capture needs --vla-cache-geometry-trace so environments are tracked")
    sys.path.insert(0, str(args.repo_root.resolve()))
    from baselines.vla_cache import run_libero_subset_eval as runner

    sys.argv = [sys.argv[0], *rest]
    state = {"env": None, "env_index": -1, "query": 0}
    log = args.shift_log.open("x", encoding="utf-8")
    timing_sink = (args.query_timing_path.open("x", encoding="utf-8")
                   if args.query_timing_path is not None else None)
    original_import = runner._import_upstream

    def hooked_import(cfg):
        upstream = original_import(cfg)
        import libero.libero.envs as libero_envs

        base = libero_envs.OffScreenRenderEnv

        class RecordedEnv(base):  # type: ignore[misc, valid-type]
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                state["env"] = self
                state["env_index"] += 1
                state["query"] = 0

        libero_envs.OffScreenRenderEnv = RecordedEnv
        original_get_action = upstream.get_action

        def shifted_get_action(*a, **k):
            result = original_get_action(*a, **k)
            query = state["query"]
            state["query"] += 1
            env = state["env"]
            if query == args.shift_after_query and env is not None:
                sim = env.env.sim
                cam_id = sim.model.camera_name2id(args.camera_name)
                before = [float(v) for v in sim.model.cam_pos[cam_id]]
                quat_before = [float(v) for v in sim.model.cam_quat[cam_id]]
                if args.yaw_deg != 0.0 and int(sim.model.cam_bodyid[cam_id]) != 0:
                    raise RuntimeError("yaw assumes the camera is attached to the world body")
                if args.shift_m != 0.0:
                    sim.model.cam_pos[cam_id][0] += args.shift_m
                if args.yaw_deg != 0.0:
                    sim.model.cam_quat[cam_id][:] = quat_mul(yaw_quat(args.yaw_deg), quat_before)
                if args.shift_m != 0.0 or args.yaw_deg != 0.0:
                    sim.forward()
                after = [float(v) for v in sim.model.cam_pos[cam_id]]
                quat_after = [float(v) for v in sim.model.cam_quat[cam_id]]
                log.write(json.dumps({
                    "env_index": state["env_index"], "after_query": query,
                    "first_shifted_query": query + 1, "camera": args.camera_name,
                    "shift_m": args.shift_m, "yaw_deg": args.yaw_deg,
                    "cam_pos_before": before, "cam_pos_after": after,
                    "cam_quat_before": quat_before, "cam_quat_after": quat_after,
                }) + "\n")
                log.flush()
            return result

        upstream.get_action = shifted_get_action
        if args.frames_dir is not None:
            import numpy as np

            def save_frames(rollout_images, idx, success, task_description, log_file=None, view="primary"):
                args.frames_dir.mkdir(parents=True, exist_ok=True)
                out = args.frames_dir / f"{view}--episode={idx}--success={success}.npz"
                np.savez_compressed(out, frames=np.stack([np.asarray(i) for i in rollout_images]))
                print(f"Saved rollout frames at path {out}")
                return str(out)

            upstream.save_rollout_video = save_frames
        if timing_sink is not None:
            import torch

            original_initialize = upstream.initialize_model
            counters = {"env": None, "task_query": 0, "process_query": 0}

            def timed_wrap(function):
                def timed(*a, **k):
                    if counters["env"] != state["env_index"]:
                        counters["env"], counters["task_query"] = state["env_index"], 0
                    torch.cuda.synchronize()
                    started = time.perf_counter_ns()
                    result = function(*a, **k)
                    torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
                    timing_sink.write(json.dumps({
                        "env_index": state["env_index"],
                        "task_query_index": counters["task_query"],
                        "process_query_index": counters["process_query"],
                        "elapsed_ms": elapsed_ms,
                        "excluded_warmup": counters["process_query"] < 3 or counters["task_query"] < 2,
                    }) + "\n")
                    timing_sink.flush()
                    counters["task_query"] += 1
                    counters["process_query"] += 1
                    return result
                return timed

            def initialize_model(*a, **k):
                result = original_initialize(*a, **k)
                # All evaluator wrappers are installed before initialization.
                upstream.get_action = timed_wrap(upstream.get_action)
                return result

            upstream.initialize_model = initialize_model
        return upstream

    runner._import_upstream = hooked_import
    try:
        return runner.main()
    finally:
        log.close()
        if timing_sink is not None:
            timing_sink.close()


if __name__ == "__main__":
    raise SystemExit(main())
