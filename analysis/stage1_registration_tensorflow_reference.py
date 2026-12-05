"""Compare diagnostic registration to pinned CPU preprocessing coordinates."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from georeuse.experiments.model_pixel_registration import CameraModelRegistration

UPSTREAM_REL = Path(
    "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/"
    "src/openvla-oft/experiments/robot"
)


def _extract(source: Path, names: set[str], namespace: dict) -> dict:
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != len(names) or {node.name for node in nodes} != names:
        raise ValueError("Pinned functions must be present exactly once")
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


def audit(source_root: Path) -> dict:
    import tensorflow as tf

    crop_path = source_root / UPSTREAM_REL / "openvla_utils.py"
    camera_path = source_root / UPSTREAM_REL / "libero/libero_utils.py"
    crop = _extract(crop_path, {"crop_and_resize"}, {"tf": tf, "OPENVLA_IMAGE_SIZE": 224})[
        "crop_and_resize"
    ]
    camera_helpers = _extract(camera_path, {"get_libero_image", "get_libero_wrist_image"}, {})
    cameras = (
        ("primary", "get_libero_image", "agentview_image"),
        ("wrist", "get_libero_wrist_image", "robot0_eye_in_hand_image"),
    )
    crop_checks = []
    pipeline_checks = []
    policy_coords = np.stack(np.meshgrid(np.arange(224), np.arange(224)), axis=-1).astype(
        np.float32
    )
    for area in (1.0, 0.9, 0.5):
        actual_crop = crop(tf.convert_to_tensor(policy_coords), area, 1).numpy()
        registration = CameraModelRegistration(224, 224, False, crop_area=area)
        expected = np.array([
            registration.model_to_raw(col, row) for row in range(224) for col in range(224)
        ]).reshape(224, 224, 2)
        crop_checks.append({
            "crop_area": area,
            "max_coordinate_error_px": float(np.abs(actual_crop - expected).max()),
        })

    for width, height in ((224, 224), (256, 256), (320, 240)):
        coords = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1).astype(
            np.float32
        )
        for camera, helper_name, key in cameras:
            rotated = camera_helpers[helper_name]({key: coords})
            if not np.array_equal(rotated, coords[::-1, ::-1]):
                raise ValueError("Pinned camera helper no longer performs a 180-degree rotation")
            resized = tf.image.resize(rotated, (224, 224), method="lanczos3", antialias=True)
            for area in (1.0, 0.9, 0.5):
                prepared = crop(resized, area, 1).numpy()
                means = prepared.reshape(16, 14, 16, 14, 2).mean(axis=(1, 3)).reshape(256, 2)
                registration = CameraModelRegistration(width, height, True, crop_area=area)
                expected = np.array([registration.raw_patch_center(patch) for patch in range(256)])
                pipeline_checks.append({
                    "camera": camera, "raw_width": width, "raw_height": height,
                    "crop_area": area,
                    "max_patch_center_coordinate_error_px": float(np.abs(means - expected).max()),
                    "mean_patch_center_l2_error_px": float(
                        np.linalg.norm(means - expected, axis=1).mean()
                    ),
                    "rotation_exact": True,
                })

    dependencies = {
        "policy_helpers": crop_path,
        "camera_helpers": camera_path,
        "tf_resize_implementation": Path(inspect.getsourcefile(tf.image.resize)),
        "tf_crop_implementation": Path(inspect.getsourcefile(tf.image.crop_and_resize)),
        "registration": Path(inspect.getsourcefile(CameraModelRegistration)),
        "analyzer": Path(__file__),
    }
    return {
        "scope": "CPU float coordinate reference through pinned camera helpers and TF crop",
        "tensorflow_version": tf.__version__,
        "crop_checks": crop_checks,
        "pipeline_checks": pipeline_checks,
        "crop_max_error_px": max(item["max_coordinate_error_px"] for item in crop_checks),
        "pipeline_patch_max_coordinate_error_px": max(
            item["max_patch_center_coordinate_error_px"] for item in pipeline_checks
        ),
        "source_paths": {key: str(value) for key, value in dependencies.items()},
        "source_sha256": {
            key: hashlib.sha256(value.read_bytes()).hexdigest()
            for key, value in dependencies.items()
        },
        "limitations": [
            "Float coordinate fields omit JPEG, uint8 rounding and photometric normalization.",
            "Lanczos-filter patch averages can deviate from nominal ray sample coordinates.",
            "Raw geometry RGB/depth orientation, optical frames and sensor epochs are unverified.",
            "This does not execute the loaded image processor or establish feature/action errors.",
            "Production geometry and policy remain unchanged.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source_root)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps({key: result[key] for key in (
        "crop_max_error_px", "pipeline_patch_max_coordinate_error_px"
    )}))


if __name__ == "__main__":
    main()
