"""Compare integrated SE3 validation with the preserved NumPy reference."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import statistics
import time
from pathlib import Path

import numpy as np

from analysis.stage1_calibration_cpu_benchmark import make_env
from georeuse.types import SE3Transform, _require_finite

class NumPyReferenceSE3(SE3Transform):
    def __post_init__(self):
        rotation = np.asarray(self.rotation, dtype=np.float64)
        translation = np.asarray(self.translation, dtype=np.float64)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)
        if rotation.shape != (3, 3):
            raise ValueError("rotation must have shape (3, 3)")
        if translation.shape != (3,):
            raise ValueError("translation must have shape (3,)")
        _require_finite("rotation", rotation)
        _require_finite("translation", translation)
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=1e-5):
            raise ValueError("rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=1e-5):
            raise ValueError("rotation determinant must be 1")


def configurations():
    rng = np.random.default_rng(703)
    for dtype in (np.float32, np.float64):
        for _ in range(100):
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(rotation) < 0:
                rotation[:, 0] *= -1
            yield rotation.astype(dtype), rng.normal(size=3).astype(dtype)
            yield (rotation + rng.normal(scale=1e-5, size=(3, 3))).astype(dtype), np.zeros(3)
        for value in (0.0, 0.999e-5, 1e-5, np.nextafter(1e-5, 0.0),
                      np.nextafter(1e-5, np.inf), 1.001e-5, 1e-4, 1.0):
            rotation = np.eye(3, dtype=dtype)
            rotation[0, 1] = value
            yield rotation, np.zeros(3)
        for delta in (0.0, 6e-6, 7e-6, 9e-6, 1.1e-5, -6e-6, -7e-6, -9e-6):
            yield (np.eye(3) * (1.0 + delta)).astype(dtype), np.zeros(3)
        for gram_delta in (np.nextafter(2e-5, 0.0), 2e-5, np.nextafter(2e-5, np.inf)):
            yield np.diag([np.sqrt(1.0 + gram_delta), 1.0, 1.0]).astype(dtype), np.zeros(3)
        for value in (np.nan, np.inf, -np.inf):
            rotation = np.eye(3, dtype=dtype)
            rotation[0, 0] = value
            yield rotation, np.zeros(3)
            yield np.eye(3), np.array([value, 0.0, 0.0], dtype=dtype)
        yield np.diag([-1.0, 1.0, 1.0]).astype(dtype), np.zeros(3)
        yield np.ones((2, 2), dtype=dtype), np.zeros(3)
        yield np.eye(3), np.zeros((1, 3), dtype=dtype)
        yield np.eye(3).tolist(), [0.0, 0.0, 0.0]
        for layout in ("readonly", "strided", "fortran"):
            rotation = np.eye(3, dtype=dtype)
            translation = np.array([0.7, -0.2, 1.5], dtype=dtype)
            if layout == "readonly":
                rotation.setflags(write=False)
                translation.setflags(write=False)
            elif layout == "strided":
                rotation = rotation[:, ::-1]
                translation = translation[::-1]
            else:
                rotation = np.asfortranarray(rotation)
            yield rotation, translation
        extreme = (1e20, 1e30) if dtype is np.float32 else (1e200, 1e308)
        for value in extreme:
            yield np.diag([value, 1.0, 1.0]).astype(dtype), np.zeros(3)
            yield np.eye(3), np.array([value, -value, value], dtype=dtype)


def verify():
    checked, accepted = 0, 0
    for rotation, translation in configurations():
        outcomes = []
        for cls in (NumPyReferenceSE3, SE3Transform):
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    pose = cls(rotation=rotation, translation=translation)
            except ValueError as error:
                outcomes.append(("error", str(error)))
            else:
                outcomes.append(("accepted", pose))
        if outcomes[0][0] != outcomes[1][0]:
            raise AssertionError("Acceptance changed")
        if outcomes[0][0] == "error":
            if outcomes[0][1] != outcomes[1][1]:
                raise AssertionError("Validation error changed")
        else:
            accepted += 1
            for field in ("rotation", "translation"):
                np.testing.assert_array_equal(getattr(outcomes[0][1], field),
                                              getattr(outcomes[1][1], field))
        checked += 1
    return checked, accepted


def paired_capture():
    from types import SimpleNamespace

    from georeuse.adapters import libero as adapter
    from georeuse.experiments.libero_correspondence import _capture_calibrated_frames

    names = ("agentview", "robot0_eye_in_hand")
    env = make_env(0.3, 45.0)
    env.sim.model.stat = SimpleNamespace(extent=2.0)
    env.sim.model.vis = SimpleNamespace(map=SimpleNamespace(znear=0.01, zfar=10.0))
    observation = {
        f"{name}_{suffix}": array for name in names
        for suffix, array in (("image", np.zeros((256, 256, 3), dtype=np.uint8)),
                              ("depth", np.full((256, 256, 1), 0.98, dtype=np.float32)))
    }
    env.env = SimpleNamespace(_get_observations=lambda *, force_update: observation)

    def capture():
        return _capture_calibrated_frames(
            env, camera_names=names, camera_height=256, camera_width=256, timestamp_s=1.0,
        )

    original = adapter.SE3Transform
    classes = {"numpy_reference": NumPyReferenceSE3, "finite_reference": SE3Transform}
    snapshots, samples = {}, {name: [] for name in classes}
    try:
        for name, cls in classes.items():
            adapter.SE3Transform = cls
            snapshots[name] = capture()
            for _ in range(30):
                capture()
        for camera in names:
            old_observation, old_calibration, old_frame = snapshots["numpy_reference"][camera]
            new_observation, new_calibration, new_frame = snapshots["finite_reference"][camera]
            assert old_calibration == new_calibration
            assert old_frame.intrinsics == new_frame.intrinsics
            assert old_frame.timestamp_s == new_frame.timestamp_s
            assert old_frame.metadata == new_frame.metadata
            for key in old_observation:
                np.testing.assert_array_equal(old_observation[key], new_observation[key])
            for field in ("rgb", "depth_m"):
                np.testing.assert_array_equal(getattr(old_frame, field), getattr(new_frame, field))
            for field in ("rotation", "translation"):
                np.testing.assert_array_equal(getattr(old_frame.world_from_camera, field),
                                              getattr(new_frame.world_from_camera, field))
        for block in range(21):
            order = tuple(classes) if block % 2 == 0 else tuple(reversed(classes))
            for name in order:
                adapter.SE3Transform = classes[name]
                started = time.perf_counter_ns()
                for _ in range(100):
                    capture()
                samples[name].append((time.perf_counter_ns() - started) / 100 / 1000)
    finally:
        adapter.SE3Transform = original
    return {"frame_equivalence_cameras": len(names), "samples_us": samples,
            "median_us": {name: statistics.median(values) for name, values in samples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    checked, accepted = verify()
    rotation = np.array([[np.cos(0.3), -np.sin(0.3), 0.0],
                         [np.sin(0.3), np.cos(0.3), 0.0], [0.0, 0.0, 1.0]])
    translation = np.array([0.7, -0.2, 1.5])
    classes = {"numpy_reference": NumPyReferenceSE3, "finite_reference": SE3Transform}
    samples = {name: [] for name in classes}
    for cls in classes.values():
        for _ in range(30):
            cls(rotation=rotation, translation=translation)
    for block in range(21):
        order = tuple(classes) if block % 2 == 0 else tuple(reversed(classes))
        for name in order:
            started = time.perf_counter_ns()
            for _ in range(100):
                classes[name](rotation=rotation, translation=translation)
            samples[name].append((time.perf_counter_ns() - started) / 100 / 1000)
    payload = {
        "equivalence_configurations": checked, "accepted": accepted,
        "numpy": np.__version__, "samples_us": samples,
        "median_us": {name: statistics.median(values) for name, values in samples.items()},
        "runtime_sha256": hashlib.sha256(Path(inspect.getfile(SE3Transform))
                                         .read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitation": "Synthetic CPU constructor and optional capture; rendering/refresh "
                      "excluded, no full-query benefit claimed. Tolerances match NumPy1.26.4 "
                      "finite-reference comparison with atol=rtol=1e-5.",
    }
    if args.capture:
        payload["paired_capture"] = paired_capture()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "equivalence_configurations", "accepted", "median_us", "limitation",
    )}, indent=2))
    if args.capture:
        print(json.dumps(payload["paired_capture"]["median_us"], indent=2))


if __name__ == "__main__":
    main()
