"""CPU source-contract audit of robosuite sensor and calibration conventions."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROBOSUITE_REL = Path(
    "third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df/robosuite"
)


def _extract(source: Path, names: set[str], namespace: dict, *, class_name=None) -> dict:
    tree = ast.parse(source.read_text())
    body = tree.body
    if class_name is not None:
        classes = [node for node in body
                   if isinstance(node, ast.ClassDef) and node.name == class_name]
        if len(classes) != 1:
            raise ValueError("Expected exactly one pinned class")
        body = classes[0].body
    nodes = [node for node in body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != len(names) or {node.name for node in nodes} != names:
        raise ValueError("Expected exactly one definition of each pinned function")
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


def _literal_assignment(source: Path, name: str):
    assignments = [
        node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    if len(assignments) != 1:
        raise ValueError(f"Expected one literal assignment for {name}")
    return ast.literal_eval(assignments[0].value)


def audit(root: Path) -> dict:
    paths = {
        "camera": root / ROBOSUITE_REL / "utils/camera_utils.py",
        "sensor": root / ROBOSUITE_REL / "environments/robot_env.py",
        "macros": root / ROBOSUITE_REL / "macros.py",
        "conventions": root / ROBOSUITE_REL / "utils/mjcf_utils.py",
    }
    mapping = _literal_assignment(paths["conventions"], "IMAGE_CONVENTION_MAPPING")
    default = _literal_assignment(paths["macros"], "IMAGE_CONVENTION")
    if mapping != {"opengl": 1, "opencv": -1} or default not in mapping:
        raise ValueError("Unsupported pinned image convention mapping")

    def make_pose(position, rotation):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = position
        return pose

    # These mathematical stubs avoid importing package initializers or log writers.
    namespace = _extract(paths["camera"], {
        "get_camera_intrinsic_matrix", "get_camera_extrinsic_matrix",
        "get_camera_transform_matrix",
    }, {"np": np, "T": SimpleNamespace(make_pose=make_pose, pose_inv=np.linalg.inv)})
    sim = SimpleNamespace(
        model=SimpleNamespace(camera_name2id=lambda name: 0, cam_fovy=np.array([45.0])),
        data=SimpleNamespace(cam_xpos=np.array([[0.0, 0.0, 0.0]]),
                             cam_xmat=np.eye(3).reshape(1, 9)),
    )
    calibration_cases = []
    sensor_cases = []
    for width, height in ((32, 24), (256, 256)):
        xx, yy = np.meshgrid(np.arange(width), np.arange(height))
        raw_rgb = np.stack((xx, yy, np.zeros_like(xx)), axis=-1)
        raw_depth = yy.astype(np.float64) / height
        sim.render = lambda _buffers=(raw_rgb, raw_depth), **kwargs: _buffers
        intrinsics = namespace["get_camera_intrinsic_matrix"](sim, "camera", height, width)
        pose = namespace["get_camera_extrinsic_matrix"](sim, "camera")
        transform = namespace["get_camera_transform_matrix"](sim, "camera", height, width)
        if not np.array_equal(pose[:3, :3], np.diag([1.0, -1.0, -1.0])):
            raise ValueError("Pinned calibration no longer performs the audited axis correction")
        projection_errors = []
        for x, y in ((2.0, 2.0), (width / 2, height / 3), (width - 3.0, height - 3.0)):
            ray = np.array([(x - intrinsics[0, 2]) / intrinsics[0, 0],
                            (y - intrinsics[1, 2]) / intrinsics[1, 1], 1.0, 1.0])
            projected = transform @ (pose @ ray)
            projection_errors.append(float(np.linalg.norm(projected[:2] / projected[2] - (x, y))))
        calibration_cases.append({
            "width": width, "height": height, "optical_axis_correction": pose.tolist(),
            "max_pinhole_roundtrip_error_px": max(projection_errors),
            "intrinsics": intrinsics.tolist(),
            "conditional_opengl_row_reflection": [0, height - 1],
        })

        for convention in ("opengl", "opencv"):
            sensor_namespace = _extract(
                paths["sensor"], {"_create_camera_sensors"}, {
                    "np": np, "macros": SimpleNamespace(IMAGE_CONVENTION=convention),
                    "IMAGE_CONVENTION_MAPPING": mapping,
                    "sensor": lambda **kwargs: lambda function: function,
                }, class_name="RobotEnv",
            )
            for camera in ("agentview", "robot0_eye_in_hand"):
                functions, names = sensor_namespace["_create_camera_sensors"](
                    SimpleNamespace(sim=sim), camera, width, height, True, None,
                )
                cache = {}
                rgb = functions[0](cache)
                depth = functions[1](cache)
                step = mapping[convention]
                rgb_exact = np.array_equal(rgb, raw_rgb[::step])
                depth_exact = np.array_equal(depth[..., 0], raw_depth[::step])
                if not rgb_exact or not depth_exact:
                    raise ValueError("Pinned RGB/depth row ordering changed")
                sensor_cases.append({
                    "width": width, "height": height, "camera": camera,
                    "convention": convention, "sensor_names": names,
                    "rgb_expected_exact": rgb_exact, "depth_expected_exact": depth_exact,
                    "first_row_original_index": int(rgb[0, 0, 1]),
                    "last_row_original_index": int(rgb[-1, 0, 1]),
                    "buffers_unmutated": bool(np.array_equal(raw_rgb[..., 1], yy)),
                })
    return {
        "scope": "Unchanged isolated sensor/calibration AST with synthetic renderer/matrix stubs",
        "default_source_convention": default, "convention_mapping": mapping,
        "calibration_cases": calibration_cases, "sensor_cases": sensor_cases,
        "source_paths": {key: str(path) for key, path in paths.items()},
        "source_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest()
                          for key, path in paths.items()},
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "conditional_findings": [
            "Default source config keeps OpenGL-rendered RGB/depth rows unflipped.",
            "Calibration uses corrected OpenCV optical axes and positive focal lengths.",
            "If runtime sensor convention is opengl, calibrated pixel rows require a vertical "
            "bridge before indexing raw observation arrays; current GeoReuse adapter adds none.",
        ],
        "limitations": [
            "No simulator renderer, physical landmarks or runtime macro values executed.",
            "Sensor decorator is identity; render and transform helpers are synthetic stubs.",
            "Source defaults do not retroactively prove historical or future runtime settings.",
            "No production calibration, RGB/depth arrays, geometry or policies changed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps({"default_source_convention": result["default_source_convention"],
                      "sensor_cases": len(result["sensor_cases"])}))


if __name__ == "__main__":
    main()
