"""Audit OpenVLA image-to-patch registration from pinned source snapshots."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Union

import numpy as np

PROJECT_RELATIVE_FILES = {
    "config": Path(
        "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/"
        "openvla-oft/checkpoints/openvla-7b-oft-finetuned-libero-spatial/config.json"
    ),
    "preprocessor_config": Path(
        "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/"
        "openvla-oft/checkpoints/openvla-7b-oft-finetuned-libero-spatial/"
        "preprocessor_config.json"
    ),
    "processor": Path(
        "cache/huggingface/modules/transformers_modules/"
        "openvla-7b-oft-finetuned-libero-spatial/processing_prismatic.py"
    ),
    "model": Path(
        "cache/huggingface/modules/transformers_modules/"
        "openvla-7b-oft-finetuned-libero-spatial/modeling_prismatic.py"
    ),
    "openvla_utils": Path(
        "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/"
        "openvla-oft/experiments/robot/openvla_utils.py"
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _resolve_source_root(source_root: Path | None) -> Path:
    if source_root is not None:
        return source_root
    local_snapshot = Path("artifacts/remote/processor_registration_sources_20261003")
    if (local_snapshot / PROJECT_RELATIVE_FILES["processor"]).is_file():
        return local_snapshot
    return Path("/rhome/satyam/projects/georeuse-vla")


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _extract_preprocess_functions(source: Path) -> dict[str, Any]:
    import tensorflow as tf
    from PIL import Image

    text = source.read_text()
    tree = ast.parse(text)
    wanted = {"resize_image_for_policy", "crop_and_resize", "center_crop_image"}
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    if {node.name for node in functions} != wanted:
        raise ValueError("Pinned preprocessing functions were not found exactly once")
    sizes = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and any(
            isinstance(target, ast.Name) and target.id == "OPENVLA_IMAGE_SIZE"
            for target in node.targets
        )
    ]
    if sizes != [224]:
        raise ValueError("Expected pinned OPENVLA_IMAGE_SIZE = 224")
    namespace = {
        "Any": Any,
        "Image": Image,
        "OPENVLA_IMAGE_SIZE": 224,
        "Tuple": tuple,
        "Union": Union,
        "np": np,
        "tf": tf,
    }
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return {
        "resize_image_for_policy": namespace["resize_image_for_policy"],
        "center_crop_image": namespace["center_crop_image"],
        "function_ast_sha256": hashlib.sha256(ast.dump(module).encode()).hexdigest(),
    }


def _rotate_patch_id_180(patch_id: int, *, rows: int, cols: int) -> int:
    row, col = divmod(patch_id, cols)
    return (rows - 1 - row) * cols + (cols - 1 - col)


def _patch_sample_centers(values: np.ndarray, *, grid: int = 16) -> np.ndarray:
    if values.shape != (224, 224, 2):
        raise ValueError("Expected prepared coordinate ramp with shape (224,224,2)")
    return values.reshape(grid, 14, grid, 14, 2).mean(axis=(1, 3)).reshape(grid * grid, 2)


def _token_grid_centers(size: int, *, grid: int = 16, sample_center: bool = False) -> np.ndarray:
    centers = []
    for patch in range(grid * grid):
        row, col = divmod(patch, grid)
        if sample_center:
            centers.append((col * size / grid + (size / grid - 1) / 2,
                            row * size / grid + (size / grid - 1) / 2))
        else:
            centers.append(((col + 0.5) * size / grid, (row + 0.5) * size / grid))
    return np.asarray(centers, dtype=np.float64)


def _inspect_processor_contract(
    processor_source: str,
    model_source: str,
    config: dict[str, Any],
    preprocessor: dict[str, Any],
) -> dict[str, Any]:
    checks = {
        "processor_resize_naive": (
            'self.image_resize_strategy == "resize-naive"' in processor_source
        ),
        "processor_applies_resize_crop_tensor_normalize": all(
            text in processor_source
            for text in ("TVF.resize", "TVF.center_crop", "TVF.to_tensor", "TVF.normalize")
        ),
        "processor_stacks_fused_channel_copies": "torch.vstack(imgs_t)" in processor_source,
        "model_splits_two_cameras_by_six_channels": "torch.split(pixel_values, [6]" in model_source,
        "model_concatenates_camera_patches": "return torch.cat(all_patches, dim=1)" in model_source,
        "model_concatenates_fused_features": (
            "torch.cat([patches, patches_fused], dim=2)" in model_source
        ),
    }
    expected = {
        "image_resize_strategy": "resize-naive",
        "image_sizes": [224, 224],
        "use_fused_vision_backbone": True,
        "preprocessor_input_sizes": [[3, 224, 224], [3, 224, 224]],
        "preprocessor_resize_size": [[224, 224], [224, 224]],
        "preprocessor_crop_output": [[224, 224], [224, 224]],
    }
    actual = {
        "image_resize_strategy": config.get("image_resize_strategy"),
        "image_sizes": config.get("image_sizes"),
        "use_fused_vision_backbone": config.get("use_fused_vision_backbone"),
        "timm_model_ids": config.get("timm_model_ids"),
        "preprocessor_input_sizes": preprocessor.get("input_sizes"),
        "preprocessor_resize_size": [
            item.get("size") for item in preprocessor.get("tvf_resize_params", [])
        ],
        "preprocessor_crop_output": [
            item.get("output_size") for item in preprocessor.get("tvf_crop_params", [])
        ],
    }
    if not all(checks.values()):
        raise ValueError(f"Unexpected processor/model source contract: {checks}")
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"Unexpected {key}: {actual.get(key)!r}")
    return {**checks, **actual}


def audit(source_root: Path | None = None) -> dict[str, Any]:
    source_root = _resolve_source_root(source_root)
    paths = {key: _require(source_root / rel) for key, rel in PROJECT_RELATIVE_FILES.items()}
    config = _read_json(paths["config"])
    preprocessor = _read_json(paths["preprocessor_config"])
    processor_source = paths["processor"].read_text()
    model_source = paths["model"].read_text()
    processor_contract = _inspect_processor_contract(
        processor_source, model_source, config, preprocessor
    )

    funcs = _extract_preprocess_functions(paths["openvla_utils"])
    resize_image_for_policy = funcs["resize_image_for_policy"]
    center_crop_image = funcs["center_crop_image"]

    coordinate = np.arange(256, dtype=np.uint8)
    xx, yy = np.meshgrid(coordinate, coordinate)
    raw_ramp = np.stack((xx, yy, np.zeros_like(xx)), axis=-1)
    resized = resize_image_for_policy(raw_ramp, 224)
    prepared = np.asarray(center_crop_image(resized), dtype=np.float64)[..., :2]
    prepared_centers = _patch_sample_centers(prepared)

    current_continuous = _token_grid_centers(256, sample_center=False)
    current_sample = _token_grid_centers(256, sample_center=True)
    rotated_continuous = current_continuous[[
        _rotate_patch_id_180(patch, rows=16, cols=16) for patch in range(256)
    ]]

    no_rotation_error = np.linalg.norm(prepared_centers - current_continuous, axis=1)
    sample_center_error = np.linalg.norm(prepared_centers - current_sample, axis=1)
    rotated_error = np.linalg.norm(prepared_centers - rotated_continuous, axis=1)

    return {
        "scope": (
            "CPU-only coordinate-ramp registration audit through unchanged pinned "
            "resize_image_for_policy and center_crop_image, plus actual "
            "processor/model source checks"
        ),
        "limitations": [
            "The coordinate ramp is synthetic, not simulator RGB/depth/pose or neural "
            "feature error.",
            "JPEG/Lanczos/uint8 effects are intentionally included, so values are "
            "measured image content, not a closed-form camera ray map.",
            "The existing 180-degree geometry rotation is reported separately; this "
            "audit does not prove or disprove that empirical convention.",
            "No production geometry, policy, tensors, historical baselines or "
            "evaluation thresholds were changed.",
        ],
        "source_root": str(source_root),
        "source_sha256": {key: _sha256(path) for key, path in paths.items()},
        "preprocess_function_ast_sha256": funcs["function_ast_sha256"],
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "processor_contract": processor_contract,
        "patch_layout": {
            "patches_per_camera": 256,
            "grid": [16, 16],
            "patch_size_pixels": 14,
            "camera_order": ["primary", "wrist"],
            "token_order": "primary patches 0-255, wrist patches 256-511",
            "fused_streams": (
                "DINO/SigLIP features share spatial patch ids and concatenate on "
                "hidden dimension"
            ),
        },
        "prepared_ramp_patch_centers_first_row_xy": prepared_centers[:16].tolist(),
        "prepared_ramp_patch_centers_last_row_xy": prepared_centers[-16:].tolist(),
        "current_geometry_full_grid_centers_first_row_xy": current_continuous[:16].tolist(),
        "current_geometry_sample_centers_first_row_xy": current_sample[:16].tolist(),
        "crop_resize_vs_current_full_grid_no_rotation": {
            "mean_l2_px": float(no_rotation_error.mean()),
            "max_l2_px": float(no_rotation_error.max()),
            "mean_x_abs_px": float(
                np.abs(prepared_centers[:, 0] - current_continuous[:, 0]).mean()
            ),
            "max_x_abs_px": float(np.abs(prepared_centers[:, 0] - current_continuous[:, 0]).max()),
            "mean_y_abs_px": float(
                np.abs(prepared_centers[:, 1] - current_continuous[:, 1]).mean()
            ),
            "max_y_abs_px": float(np.abs(prepared_centers[:, 1] - current_continuous[:, 1]).max()),
        },
        "crop_resize_vs_sample_center_no_rotation": {
            "mean_l2_px": float(sample_center_error.mean()),
            "max_l2_px": float(sample_center_error.max()),
        },
        "crop_resize_vs_current_full_grid_with_existing_180_rotation": {
            "mean_l2_px": float(rotated_error.mean()),
            "max_l2_px": float(rotated_error.max()),
            "interpretation": (
                "Large by construction if comparing model image coordinates to the "
                "historical raw-camera rotated geometry convention; keep this "
                "separate from the crop/resize registration gap."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source_root)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    no_rotation = result["crop_resize_vs_current_full_grid_no_rotation"]
    print(
        json.dumps(
            {
                "mean_l2_no_rotation_px": no_rotation["mean_l2_px"],
                "max_l2_no_rotation_px": no_rotation["max_l2_px"],
                "processor_resize_strategy": result["processor_contract"][
                    "image_resize_strategy"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
