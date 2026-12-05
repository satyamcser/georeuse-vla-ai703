"""Execute pinned crop code on a CPU coordinate ramp, not simulator/model pixels."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


def audit(source):
    import numpy as np
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    text = Path(source).read_text()
    tree = ast.parse(text)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "crop_and_resize"]
    if len(functions) != 1:
        raise ValueError("Unique pinned crop function required")
    resolutions = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
                   and isinstance(node.value, ast.Constant)
                   and any(isinstance(target, ast.Name) and target.id == "OPENVLA_IMAGE_SIZE"
                           for target in node.targets)]
    if resolutions != [224]:
        raise ValueError("Expected explicit pinned model resolution224")
    namespace = {"tf": tf, "OPENVLA_IMAGE_SIZE": 224}
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    coordinate = np.arange(224, dtype=np.float32)
    xx, yy = np.meshgrid(coordinate, coordinate)
    ramp = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    crop = namespace["crop_and_resize"]
    actual = crop(tf.constant(ramp), 0.9, 1).numpy()
    control = crop(tf.constant(ramp), 1.0, 1).numpy()
    scale = np.sqrt(0.9)
    expected = (1 - scale) * 223 / 2 + scale * xx.astype(np.float64)
    affine_error = float(np.max(np.abs(actual[..., 0] - expected)))
    identity_error = float(np.max(np.abs(control - ramp)))
    # Average output pixel samples within each 14x14 patch, not an encoder response.
    sampled_centers = actual[:, :, 0].reshape(16, 14, 16, 14).mean(axis=(1, 3))
    full_grid_centers = ramp[:, :, 0].reshape(16, 14, 16, 14).mean(axis=(1, 3))
    displacement = np.abs(sampled_centers - full_grid_centers)
    if identity_error > 1e-4 or affine_error > 1e-4:
        raise ValueError("Pinned crop does not match expected sampling contract")
    return {
        "source": str(source), "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "function_ast_sha256": hashlib.sha256(ast.dump(functions[0]).encode()).hexdigest(),
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "resolution": 224, "crop_area": 0.9, "crop_axis_scale": float(scale),
        "identity_control_max_error_px": identity_error,
        "affine_sampling_max_error_px": affine_error,
        "max_patch_center_x_displacement_px": float(displacement.max()),
        "mean_patch_center_x_displacement_px": float(displacement.mean()),
        "cropped_patch_center_x_first_row": sampled_centers[0].tolist(),
        "full_grid_patch_center_x_first_row": full_grid_centers[0].tolist(),
        "scope": "CPU coordinate ramp through unchanged isolated upstream crop function",
        "limitations": [
            "Not actual simulator RGB, image encoder features or neural safety/error.",
            "224-domain only; raw256 resize/JPEG/interpolation and flip need registration too.",
            "Existing full-camera geometry grid plus rotation does not encode this crop transform.",
            "No production policy/camera calibration changed; historical results preserved.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({key: result[key] for key in (
        "identity_control_max_error_px", "affine_sampling_max_error_px",
        "max_patch_center_x_displacement_px",
    )}))


if __name__ == "__main__":
    main()
