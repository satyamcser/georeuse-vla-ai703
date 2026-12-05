"""CPU audit of calibrated rays and witnessed source poses from saved captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.stage1_frame_coherence_report import verified_arrays
from analysis.stage1_sensor_origin_report import paired_origin
from georeuse.experiments.calibrated_model_registration import CalibratedModelRegistration
from georeuse.experiments.frame_coherence_capture import CAMERAS
from georeuse.experiments.model_pixel_registration import CameraModelRegistration
from georeuse.types import CameraIntrinsics, SE3Transform

CALIBRATION_SHA = "320d1fccc23ea09334d747093c12ec014fdad072b71308026cf1dfe48db98afb"
BINDING_SHA = "f282a5a48dd215363ce3f981ce4126d91639c6e00fa530f0615cd5ab598372a8"


def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def sampled_calibration(state, camera, width, height):
    names = state["camera_names"]
    if len(names) != len(set(names)) or camera not in names:
        raise ValueError("Ambiguous sampled camera identity")
    index = names.index(camera)
    fovy = float(state["cam_fovy"][index])
    if not np.isfinite(fovy) or not 0 < fovy < 180:
        raise ValueError("Invalid sampled field of view")
    focal = 0.5 * height / np.tan(fovy * np.pi / 360)
    intrinsics = CameraIntrinsics(width, height, focal, focal, width / 2, height / 2)
    rotation = np.asarray(state["cam_xmat"][index], dtype=np.float64).reshape(3, 3)
    pose = SE3Transform(
        rotation @ np.diag([1.0, -1.0, -1.0]),
        np.asarray(state["cam_xpos"][index], dtype=np.float64),
    )
    return intrinsics, pose


def derived_metric_depth(normalized, coefficients):
    """Private offline derivation from witnessed normalized samples, not a runtime witness."""
    depth = np.array(normalized, dtype=np.float64, copy=True)
    if depth.ndim != 3 or depth.shape[-1] != 1:
        raise ValueError("Expected normalized depth shape (H, W, 1)")
    if not np.all(np.isfinite(depth)) or np.any(depth < 0) or np.any(depth > 1):
        raise ValueError("Unsupported normalized depth")
    extent, znear, zfar = (float(coefficients[key]) for key in ("extent", "znear", "zfar"))
    if not all(np.isfinite([extent, znear, zfar])) or not extent > 0 or not 0 < znear < zfar:
        raise ValueError("Invalid sampled clipping coefficients")
    near, far = znear * extent, zfar * extent
    np.multiply(depth, 1.0 - near / far, out=depth)
    np.subtract(1.0, depth, out=depth)
    np.divide(near, depth, out=depth)
    return depth[:, :, 0]


def renderer_contract(root):
    root = Path(root)
    report = json.loads((root / "result.json").read_text())
    if (root / "exit_code.txt").read_text().strip() != "0" or not report["gate_passed"]:
        raise ValueError("Renderer calibration gate failed")
    if any(
        report["loaded_sources"][key]["sha256"] != expected
        for key, expected in (
            ("calibration", CALIBRATION_SHA),
            ("binding", BINDING_SHA),
        )
    ):
        raise ValueError("Renderer sources differ from audited pins")
    path = root / "frames.npz"
    if pin(path)["sha256"] != report["frames_sha256"]:
        raise ValueError("Renderer frame hash mismatch")
    cases = []
    with np.load(path, allow_pickle=False) as arrays:
        for case in report["cases"]:
            tag = case["case"]
            metric = arrays[f"{tag}_metric_depth"]
            height, width = metric.shape
            k = arrays[f"{tag}_intrinsics"]
            pose = arrays[f"{tag}_world_from_cv"]
            bridge = CalibratedModelRegistration(
                CameraModelRegistration(
                    width,
                    height,
                    False,
                    crop_area=1,
                    policy_width=width,
                    policy_height=height,
                    model_width=width,
                    model_height=height,
                ),
                CameraIntrinsics(width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2]),
                "opengl",
            )
            segmentation = arrays[f"{tag}_segmentation"]
            # The saved asset-free XML declares the world plane as geom0 (mjOBJ_GEOM=5).
            rows, cols = np.where((segmentation[:, :, 0] == 5) & (segmentation[:, :, 1] == 0))
            world = bridge.backproject_model(
                np.column_stack((cols, rows)),
                metric[rows, cols],
                SE3Transform(pose[:3, :3], pose[:3, 3]),
            )
            residual = float(np.abs(world[:, 2]).max())
            expected = case["candidates"]["cv_bridge_half_center"]
            if len(rows) != expected["samples"] or not np.isclose(
                residual, expected["max_world_plane_residual_m"], atol=1e-12, rtol=0
            ):
                raise ValueError("Composed mapping does not reproduce saved renderer rays")
            cases.append(
                {"case": tag, "samples": len(rows), "max_world_plane_residual_m": residual}
            )
    return {"result": pin(root / "result.json"), "frames": pin(path), "cases": cases}


def analyze(root, renderer_root):
    root = Path(root).resolve()
    renderer = renderer_contract(renderer_root)
    if (root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("Frame diagnostic did not exit successfully")
    summaries = list((root / "logs").glob("*-subset-summary.json"))
    if len(summaries) != 1:
        raise ValueError("Expected exactly one diagnostic summary")
    summary = json.loads(summaries[0].read_text())
    if (
        summary["georeuse_cache_mode"] != "off"
        or summary["temporal_frame_protocol"] != "cache-epoch"
    ):
        raise ValueError("Unsupported frame diagnostic protocol")
    if not summary["config"]["center_crop"]:
        raise ValueError("This audit is pinned to the tested crop-on protocol")
    if summary["config"]["num_images_in_input"] != 2:
        raise ValueError("Expected two input cameras")
    records = [
        json.loads(line) for line in (root / "frame_coherence.jsonl").read_text().splitlines()
    ]
    if not records or records[0]["kind"] != "header":
        raise ValueError("Missing frame header")
    observations = []
    for index, row in enumerate(records[1:]):
        if (row["episode"], row["query"]) != (0, index) or not row["source_association_known"]:
            raise ValueError("Unsupported query/frame binding")
        arrays = verified_arrays(root, row)
        calibration_sources = row["runtime_facts"]["calibration_sources"]
        for name in ("get_camera_intrinsic_matrix", "get_camera_extrinsic_matrix"):
            if name not in calibration_sources:
                raise ValueError("Missing saved calibration source pin")
        for source in calibration_sources.values():
            if source["sha256"] != CALIBRATION_SHA:
                raise ValueError("Saved task calibration differs from measured renderer")
        for stream, camera in CAMERAS.items():
            model = row["model_sensor_origins"]
            fresh = row["geometry_sensor_origins"][stream]
            origins = paired_origin(
                model["streams"][stream], fresh["origins"], model, fresh["context"]
            )
            if not origins["known"]:
                raise ValueError("Missing witnessed raw sampling origin")
            before = model["streams"][stream]["rgb"]["state_before"]
            after = fresh["origins"]["rgb"]["state_before"]
            height, width, channels = arrays[f"model_raw_{stream}_rgb"].shape
            if (
                channels != 3
                or before["image_convention"] != "opengl"
                or after["image_convention"] != "opengl"
            ):
                raise ValueError("Unsupported saved sensor array convention")
            if (height, width) != (summary["config"]["env_img_res"],) * 2:
                raise ValueError("Raw array shape differs from saved environment configuration")
            source_k, source_pose = sampled_calibration(before, camera, width, height)
            target_k, target_pose = sampled_calibration(after, camera, width, height)
            if not np.array_equal(target_k.matrix, arrays[f"geometry_{stream}_intrinsics"]):
                raise ValueError("Saved fresh calibration does not match sampled field of view")
            if not np.array_equal(
                target_pose.matrix, arrays[f"geometry_{stream}_world_from_camera"]
            ):
                raise ValueError("Saved fresh calibration does not match witnessed camera pose")
            bridge = CalibratedModelRegistration(
                CameraModelRegistration(width, height, True),
                source_k,
                "opengl",
            )
            target_bridge = CalibratedModelRegistration(bridge.samples, target_k, "opengl")
            depth = derived_metric_depth(
                arrays[f"model_raw_{stream}_normalized_depth"], before["depth_conversion"]
            )
            if depth.shape != (height, width):
                raise ValueError("Saved RGB/depth dimensions differ")
            yy, xx = np.indices(depth.shape)
            raw = np.column_stack((xx.ravel(), yy.ravel()))
            source_pixels = bridge.cv_to_model(bridge.raw_to_cv(raw))
            selected = bridge.model_in_bounds(source_pixels)
            pixels = source_pixels[selected]
            world = bridge.backproject_model(pixels, depth.ravel()[selected], source_pose)
            projection = target_bridge.project_world(world, target_pose)
            retained = projection.in_bounds
            movement = np.linalg.norm(projection.pixels[retained] - pixels[retained], axis=1)
            observations.append(
                {
                    "query": index,
                    "stream": stream,
                    "raw_pixels": int(depth.size),
                    "source_crop_samples": int(selected.sum()),
                    "target_in_crop_samples": int(retained.sum()),
                    "excluded_target_samples": int((~retained).sum()),
                    "static_world_camera_reprojection_model_px": {
                        "mean": float(movement.mean()),
                        "max": float(movement.max()),
                        "p95": float(np.quantile(movement, 0.95)),
                    },
                    "sampling_gap_ms": origins["raw_to_fresh_sampling_gap_ms"],
                    "source_pose_witnessed": True,
                    "fresh_rgb_pose_witnessed": True,
                    "source_metric_derivation": (
                        "offline from witnessed normalized depth and coefficients"
                    ),
                    "fresh_metric_depth_lineage_known": origins["fresh_metric_depth_lineage_known"],
                    "occlusion_validated": False,
                    "feature_reference_compatible": False,
                }
            )
    statistics = {}
    for stream in CAMERAS:
        rows = [row for row in observations if row["stream"] == stream]
        count = sum(row["target_in_crop_samples"] for row in rows)
        statistics[stream] = {
            "camera_query_samples": len(rows),
            "source_crop_samples": sum(row["source_crop_samples"] for row in rows),
            "target_in_crop_samples": count,
            "excluded_target_samples": sum(row["excluded_target_samples"] for row in rows),
            "sample_weighted_mean_camera_reprojection_model_px": sum(
                row["static_world_camera_reprojection_model_px"]["mean"]
                * row["target_in_crop_samples"]
                for row in rows
            )
            / count,
            "max_camera_reprojection_model_px": max(
                row["static_world_camera_reprojection_model_px"]["max"] for row in rows
            ),
        }
    return {
        "run_root": str(root),
        "renderer": renderer,
        "frame_records": pin(root / "frame_coherence.jsonl"),
        "summary": pin(summaries[0]),
        "queries": len(records) - 1,
        "camera_samples": len(observations),
        "statistics": statistics,
        "observations": observations,
        "fresh_metric_known_samples": sum(
            row["fresh_metric_depth_lineage_known"] for row in observations
        ),
        "registered_feature_errors_supported": False,
        "physical_task_registration_validated": False,
        "limitations": [
            "Reprojection assumes each source world point stays fixed; "
            "it is not observed object motion.",
            "Target crop membership does not validate visibility or occlusion.",
            "Source metric depth is a new offline derivation; "
            "historical runtime lineage is unchanged.",
            "No cross-run assignment of sensor poses to 2111 feature tensors.",
            "JPEG/filter footprints are not replaced by the analytic sample-coordinate mapping.",
            "No neural safety, quality parity, FLOPs or speedup claim.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--renderer-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve existing reports; choose a new output")
    report = analyze(args.run_root, args.renderer_root)
    report["analyzer"] = pin(__file__)
    report["mapping"] = pin(
        Path(__file__).parents[1] / "georeuse/experiments/calibrated_model_registration.py"
    )
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "queries",
                    "camera_samples",
                    "statistics",
                    "fresh_metric_known_samples",
                    "registered_feature_errors_supported",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
