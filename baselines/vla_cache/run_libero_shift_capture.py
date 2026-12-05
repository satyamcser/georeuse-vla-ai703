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

Usage: run_libero_shift_capture.py --repo-root R --shift-m 0.03 --shift-log L.jsonl
       [--shift-after-query 1] <run_libero_subset_eval arguments>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--shift-m", type=float, required=True)
    parser.add_argument("--shift-after-query", type=int, default=1)
    parser.add_argument("--shift-log", type=Path, required=True)
    parser.add_argument("--camera-name", default="agentview")
    args, rest = parser.parse_known_args()
    if "--vla-cache-geometry-trace" not in rest:
        parser.error("The capture needs --vla-cache-geometry-trace so environments are tracked")
    sys.path.insert(0, str(args.repo_root.resolve()))
    from baselines.vla_cache import run_libero_subset_eval as runner

    sys.argv = [sys.argv[0], *rest]
    state = {"env": None, "env_index": -1, "query": 0}
    log = args.shift_log.open("x", encoding="utf-8")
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
                if args.shift_m != 0.0:
                    sim.model.cam_pos[cam_id][0] += args.shift_m
                    sim.forward()
                after = [float(v) for v in sim.model.cam_pos[cam_id]]
                log.write(json.dumps({
                    "env_index": state["env_index"], "after_query": query,
                    "first_shifted_query": query + 1, "camera": args.camera_name,
                    "shift_m": args.shift_m, "cam_pos_before": before, "cam_pos_after": after,
                }) + "\n")
                log.flush()
            return result

        upstream.get_action = shifted_get_action
        return upstream

    runner._import_upstream = hooked_import
    try:
        return runner.main()
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
