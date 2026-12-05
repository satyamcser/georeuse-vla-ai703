"""Profile CPU capture preparation and correspondence with synthetic sensors.

Uses real pinned calibration/depth helpers but creates no simulator or renderer.
Sensor-refresh cost is intentionally excluded and must be measured separately.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import inspect
import json
import platform
import pstats
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analysis.stage1_calibration_cpu_benchmark import make_env
from georeuse.experiments import libero_correspondence
from georeuse.experiments.libero_correspondence import (
    _capture_calibrated_frames,
    summarize_token_correspondence,
)
from georeuse.geometry import correspond_tokens
from georeuse.types import TokenGrid


def compare_capture(capture):
    from robosuite.utils.camera_utils import get_real_depth_map

    actual_helper = libero_correspondence._metric_depth_from_normalized

    def reference_helper(sim, depth):
        return get_real_depth_map(sim, np.asarray(depth, dtype=np.float64))

    helpers = {"pinned_reference": reference_helper, "private_buffer": actual_helper}
    snapshots = {}
    samples = {name: [] for name in helpers}
    try:
        for name, helper in helpers.items():
            libero_correspondence._metric_depth_from_normalized = helper
            snapshots[name] = capture()
            for _ in range(30):
                capture()
        for camera in snapshots["pinned_reference"]:
            old_observation, old_calibration, old_frame = snapshots["pinned_reference"][camera]
            new_observation, new_calibration, new_frame = snapshots["private_buffer"][camera]
            assert old_calibration == new_calibration
            for key in old_observation:
                np.testing.assert_array_equal(old_observation[key], new_observation[key])
            assert old_frame.intrinsics == new_frame.intrinsics
            assert old_frame.metadata == new_frame.metadata
            assert old_frame.timestamp_s == new_frame.timestamp_s
            for field in ("rgb", "depth_m"):
                np.testing.assert_array_equal(getattr(old_frame, field), getattr(new_frame, field))
            for field in ("rotation", "translation"):
                np.testing.assert_array_equal(getattr(old_frame.world_from_camera, field),
                                              getattr(new_frame.world_from_camera, field))
        for block in range(21):
            order = tuple(helpers) if block % 2 == 0 else tuple(reversed(helpers))
            for name in order:
                libero_correspondence._metric_depth_from_normalized = helpers[name]
                started = time.perf_counter_ns()
                for _ in range(100):
                    capture()
                samples[name].append((time.perf_counter_ns() - started) / 100 / 1000)
    finally:
        libero_correspondence._metric_depth_from_normalized = actual_helper
    return {"samples_us": samples,
            "median_us": {name: statistics.median(values) for name, values in samples.items()},
            "frame_equivalence_cameras": len(snapshots["pinned_reference"])}


def profile_function(function, iterations):
    for _ in range(30):
        function()
    samples = []
    for _ in range(21):
        started = time.perf_counter_ns()
        for _ in range(iterations):
            function()
        samples.append((time.perf_counter_ns() - started) / iterations / 1000)
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(iterations):
        function()
    profiler.disable()
    stats = pstats.Stats(profiler)
    functions = []
    for (filename, line, name), (primitive, total, self_s, cumulative_s, _callers) in (
        stats.stats.items()
    ):
        functions.append({
            "file": filename, "line": line, "function": name,
            "primitive_calls": primitive, "total_calls": total,
            "self_us_per_iteration": self_s * 1e6 / iterations,
            "cumulative_us_per_iteration": cumulative_s * 1e6 / iterations,
        })
    return {
        "median_us": statistics.median(samples), "samples_us": samples,
        "profile_top_cumulative": sorted(
            functions, key=lambda row: row["cumulative_us_per_iteration"], reverse=True,
        )[:20],
        "profile_top_self": sorted(
            functions, key=lambda row: row["self_us_per_iteration"], reverse=True,
        )[:20],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cameras = ("agentview", "robot0_eye_in_hand")
    env = make_env(0.3, 45.0)
    env.sim.model.stat = SimpleNamespace(extent=2.0)
    env.sim.model.vis = SimpleNamespace(map=SimpleNamespace(znear=0.01, zfar=10.0))
    observation = {
        f"{camera}_{suffix}": array
        for camera in cameras
        for suffix, array in (
            ("image", np.zeros((256, 256, 3), dtype=np.uint8)),
            ("depth", np.full((256, 256, 1), 0.98, dtype=np.float32)),
        )
    }
    env.env = SimpleNamespace(_get_observations=lambda *, force_update: observation)

    def capture():
        return _capture_calibrated_frames(
            env, camera_names=cameras, camera_height=256, camera_width=256, timestamp_s=1.0,
        )

    source = capture()["robot0_eye_in_hand"][2]
    env.sim.data.cam_xpos[1, 0] += 0.015
    target = capture()["robot0_eye_in_hand"][2]
    grid = TokenGrid(rows=16, cols=16, image_height=256, image_width=256)

    def correspondence():
        return correspond_tokens(source, target, grid, grid, target_depth_tolerance_m=0.03)

    field = correspondence()
    rows = {
        "two_camera_capture_without_refresh": profile_function(capture, 100),
        "one_camera_correspondence": profile_function(correspondence, 100),
        "one_camera_correspondence_summary": profile_function(
            lambda: summarize_token_correspondence(field), 100,
        ),
    }
    from robosuite.utils import camera_utils

    paths = {
        Path(__file__), Path(inspect.getfile(_capture_calibrated_frames)),
        Path(inspect.getfile(correspond_tokens)), Path(camera_utils.__file__),
    }
    payload = {
        "python": platform.python_version(), "numpy": np.__version__, "rows": rows,
        "paired_capture": compare_capture(capture),
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(paths)},
        "limitation": "Synthetic 256x256 RGB-D; refresh and rendering excluded. "
                      "cProfile cumulative buckets overlap and cannot be summed. "
                      "Profile timings are diagnostic, not production/full-query timings.",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"median_us": row["median_us"],
                            "top": row["profile_top_cumulative"][:8]}
                      for name, row in rows.items()}, indent=2))
    print(json.dumps(payload["paired_capture"]["median_us"], indent=2))


if __name__ == "__main__":
    main()
