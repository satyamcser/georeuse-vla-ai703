"""CPU-only camera calibration cost probe using pinned simulator helpers.

No renderer, environment, model, or CUDA context is created. Candidate functions
are isolated here; the active rollout implementation is not patched.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from georeuse.experiments.libero_smoke import extract_camera_calibration


def candidate_calibration(env, *, camera_names, camera_height, camera_width, projection):
    from robosuite.utils.camera_utils import (
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
    )
    from robosuite.utils.transform_utils import pose_inv

    result = {}
    for name in camera_names:
        intrinsics = np.asarray(get_camera_intrinsic_matrix(
            env.sim, name, camera_height, camera_width,
        ), dtype=np.float64)
        pose = np.asarray(get_camera_extrinsic_matrix(env.sim, name), dtype=np.float64)
        item = {"intrinsics": intrinsics.tolist(), "world_from_camera": pose.tolist()}
        if projection:
            expanded = np.eye(4)
            expanded[:3, :3] = intrinsics
            item["world_to_pixel"] = (expanded @ pose_inv(pose)).tolist()
        result[name] = item
    return result


def make_env(angle, fovy):
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    model = SimpleNamespace(
        camera_name2id=lambda name: ("agentview", "robot0_eye_in_hand").index(name),
        cam_fovy=np.array([fovy, fovy + 5.0]),
    )
    data = SimpleNamespace(
        cam_xpos=np.array([[0.7, -0.2, 1.5], [-0.3, 0.4, 0.9]]),
        cam_xmat=np.stack([rotation.reshape(9), rotation.T.reshape(9)]),
    )
    return SimpleNamespace(sim=SimpleNamespace(model=model, data=data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from robosuite.utils import camera_utils, transform_utils

    names = ("agentview", "robot0_eye_in_hand")
    configurations = 0
    for angle in (0.0, 0.3, -1.7, np.pi):
        for fovy in (30.0, 45.0, 70.0):
            for height, width in ((128, 128), (224, 224), (96, 160)):
                env = make_env(angle, fovy)
                kwargs = dict(camera_names=names, camera_height=height, camera_width=width)
                expected = extract_camera_calibration(env, **kwargs)
                full = candidate_calibration(env, **kwargs, projection=True)
                reduced = candidate_calibration(env, **kwargs, projection=False)
                if full != expected:
                    raise AssertionError("Full calibration candidate differs from upstream")
                for name in names:
                    for field in ("intrinsics", "world_from_camera"):
                        if reduced[name][field] != expected[name][field]:
                            raise AssertionError("Required runtime calibration differs")
                configurations += 1

    env = make_env(0.3, 45.0)
    kwargs = dict(camera_names=names, camera_height=224, camera_width=224)
    functions = {
        "current_full": lambda: extract_camera_calibration(env, **kwargs),
        "recompose_full": lambda: candidate_calibration(env, **kwargs, projection=True),
        "required_only": lambda: candidate_calibration(env, **kwargs, projection=False),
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
    payload = {
        "equivalence_configurations": configurations,
        "python": platform.python_version(), "numpy": np.__version__,
        "samples_us": samples,
        "median_us": {name: statistics.median(values) for name, values in samples.items()},
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(inspect.getfile(extract_camera_calibration)),
                         Path(camera_utils.__file__), Path(transform_utils.__file__),
                         Path(__file__))
        },
        "limitation": "Synthetic poses with real pinned camera helpers; CPU calibration "
                      "only, not full capture or rollout speedup. Reduced candidate omits "
                      "projection metadata and would require explicit runtime-only opt-in.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "equivalence_configurations", "median_us", "limitation",
    )}, indent=2))


if __name__ == "__main__":
    main()
