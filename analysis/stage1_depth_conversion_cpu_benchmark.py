"""Compare pinned depth conversion with private-buffer NumPy operations."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from georeuse.experiments.libero_correspondence import (
    _metric_depth_from_normalized as private_buffer_depth,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from robosuite.utils.camera_utils import get_real_depth_map

    checked = 0
    rng = np.random.default_rng(703)
    for shape in ((2, 3), (128, 128), (256, 256)):
        for dtype in (np.float32, np.float64):
            for layout in ("contiguous", "strided", "readonly"):
                depth = rng.uniform(0.0, 1.0, size=shape).astype(dtype)
                depth.flat[0], depth.flat[-1] = 0.0, 1.0
                if layout == "strided":
                    depth = depth[:, ::-1]
                elif layout == "readonly":
                    depth.setflags(write=False)
                original = depth.copy()
                for near, far, extent in ((0.01, 10.0, 2.0), (0.02, 100.0, 1.0),
                                          (0.1, 1.0, 0.7)):
                    sim = SimpleNamespace(model=SimpleNamespace(
                        stat=SimpleNamespace(extent=extent),
                        vis=SimpleNamespace(map=SimpleNamespace(znear=near, zfar=far)),
                    ))
                    expected = get_real_depth_map(sim, np.asarray(depth, dtype=np.float64))
                    actual = private_buffer_depth(sim, depth)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(depth, original)
                    if np.shares_memory(actual, depth):
                        raise AssertionError("Metric output must not alias sensor storage")
                    checked += 1
    for value in (-1.0, 1.01, np.nan, np.inf, -np.inf):
        depth = np.array([[value]], dtype=np.float64)
        for function in (get_real_depth_map, private_buffer_depth):
            try:
                function(sim, depth)
            except AssertionError:
                pass
            else:
                raise AssertionError("Invalid normalized depth must fail")
    rows = []
    sim.model.vis.map.znear, sim.model.vis.map.zfar = 0.01, 10.0
    sim.model.stat.extent = 2.0
    for dtype in (np.float32, np.float64):
        for size in (128, 256):
            depth = rng.uniform(0.0, 1.0, size=(size, size)).astype(dtype)
            functions = {
                "pinned_reference": lambda depth=depth: get_real_depth_map(
                    sim, np.asarray(depth, dtype=np.float64),
                ),
                "private_buffer": lambda depth=depth: private_buffer_depth(sim, depth),
            }
            samples = {name: [] for name in functions}
            for function in functions.values():
                for _ in range(30):
                    function()
            for block in range(21):
                order = tuple(functions) if block % 2 == 0 else tuple(reversed(functions))
                for name in order:
                    started = time.perf_counter_ns()
                    for _ in range(100):
                        functions[name]()
                    samples[name].append((time.perf_counter_ns() - started) / 100 / 1000)
            rows.append({"dtype": str(dtype), "image_size": size, "samples_us": samples,
                         "median_us": {name: statistics.median(values)
                                       for name, values in samples.items()}})
    payload = {
        "equivalence_configurations": checked, "invalid_cases": 5,
        "rows": rows,
        "pinned_reference_sha256": hashlib.sha256(Path(
            inspect.getfile(get_real_depth_map)
        ).read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime_sha256": hashlib.sha256(Path(inspect.getfile(private_buffer_depth))
                                         .read_bytes()).hexdigest(),
        "limitation": "Synthetic CPU depth conversion only; same float64 arithmetic "
                      "and operation order, private output buffer, no full-query claim.",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"equivalence_configurations": checked, "rows": [
        {key: value for key, value in row.items() if key != "samples_us"} for row in rows
    ]}, indent=2))


if __name__ == "__main__":
    main()
