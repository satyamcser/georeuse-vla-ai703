"""CPU static-world patch-center discrepancies on verified original model frames."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.stage1_frame_coherence_report import verified_arrays
from analysis.stage1_joint_capture_report import load_tensors, loaded_pins, records, verify_join
from analysis.stage1_registered_frame_audit import (
    derived_metric_depth,
    renderer_contract,
    sampled_calibration,
)
from analysis.stage1_temporal_trace_report import summarize_rows
from georeuse.experiments.calibrated_model_registration import CalibratedModelRegistration
from georeuse.experiments.frame_coherence_capture import CAMERAS
from georeuse.experiments.model_pixel_registration import CameraModelRegistration
from georeuse.geometry import TokenCorrespondence
from georeuse.transport import build_georeuse_transport_plan

DEPTH_TOLERANCE_M = 0.03


def check_query_input(temporal, frame, tensors):
    import torch

    if (temporal["episode_index"], temporal["query_index"]) != (frame["episode"], frame["query"]):
        raise ValueError("Actual model input belongs to another query")
    pixels = tensors["pixel_values"].contiguous()
    actual = {
        "shape": list(pixels.shape),
        "dtype": str(pixels.dtype),
        "sha256": hashlib.sha256(pixels.view(torch.uint8).numpy().tobytes()).hexdigest(),
    }
    if actual != temporal["model_pixel_tensor"]:
        raise ValueError("Captured vision input differs from actual predict input")


def check_selection(selection, temporal, index, camera_index, stream):
    chosen = selection["summary"]
    if (
        selection["call_index"] != 2 * (index - 1) + camera_index
        or chosen["stream"] != stream
        or chosen["token_offset"] != 1 + 256 * camera_index
    ):
        raise ValueError("Official selection camera/query ordering differs")
    static = set(temporal["static_calls"][camera_index]["selected_patch_ids"])
    remaining, attention = (
        set(chosen["remaining_patch_ids"]),
        set(chosen["top_attention_patch_ids"]),
    )
    if (
        static - attention != remaining
        or len(static) != chosen["static_patch_count"]
        or len(remaining) != chosen["remaining_patch_count"]
        or len(attention) != chosen["top_attention_count"]
        or set(chosen["remaining_token_ids"]) != {i + chosen["token_offset"] for i in remaining}
    ):
        raise ValueError("Actual static/attention selection does not reproduce source footprint")
    return chosen


def nearest_depth(depth, pixels):
    depth, pixels = np.asarray(depth, dtype=np.float64), np.asarray(pixels, dtype=np.float64)
    if depth.ndim != 2 or pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("Invalid depth sampling dimensions")
    values = np.full(len(pixels), np.nan)
    finite = np.all(np.isfinite(pixels), axis=1)
    indices = np.zeros((len(pixels), 2), dtype=np.int64)
    indices[finite] = np.floor(pixels[finite] + 0.5).astype(np.int64)
    valid = finite & (indices[:, 0] >= 0) & (indices[:, 0] < depth.shape[1])
    valid &= (indices[:, 1] >= 0) & (indices[:, 1] < depth.shape[0])
    values[valid] = depth[indices[valid, 1], indices[valid, 0]]
    valid &= np.isfinite(values) & (values > 0)
    return values, valid


def feature_metrics(source, target):
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if source.ndim != 1 or target.shape != source.shape or source.size == 0:
        raise ValueError("Incompatible feature vectors")
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("Nonfinite feature vector")
    source_norm, target_norm = np.linalg.norm(source), np.linalg.norm(target)
    error = np.linalg.norm(source - target)
    cosine = (
        None
        if source_norm == 0 or target_norm == 0
        else float(1 - np.clip(np.dot(source, target) / (source_norm * target_norm), -1, 1))
    )
    return {
        "cosine_distance": cosine,
        "relative_l2": None if target_norm == 0 else float(error / target_norm),
        "component_rmse": float(error / np.sqrt(source.size)),
    }


def correspondence(source, target, source_pose, target_pose, source_depth, target_depth):
    if source.samples != target.samples:
        raise ValueError("Source and target model sample layouts differ")
    layout = source.samples
    if np.shape(source_depth) != (layout.raw_height, layout.raw_width) or np.shape(
        target_depth
    ) != (layout.raw_height, layout.raw_width):
        raise ValueError("Depth image dimensions differ from original camera")
    count = layout.patch_rows * layout.patch_cols
    raw = np.array([layout.raw_patch_center(index) for index in range(count)])
    pixels = source.cv_to_model(source.raw_to_cv(raw))
    depths, valid = nearest_depth(source_depth, raw)
    points = np.zeros((count, 3), dtype=np.float64)
    points[valid] = source.backproject_model(pixels[valid], depths[valid], source_pose)
    projected = target.project_world(points, target_pose)
    # Invalid source entries carry finite placeholders only to keep projection contracts intact.
    target_raw = np.full((count, 2), np.nan)
    in_bounds = valid & projected.in_bounds
    target_raw[in_bounds] = target.cv_to_raw(target.model_to_cv(projected.pixels[in_bounds]))
    observed, observed_valid = nearest_depth(target_depth, target_raw)
    residual = projected.depth_m - observed
    statuses = np.full(count, "invalid_source_depth", dtype=object)
    statuses[valid & (projected.depth_m <= 0)] = "behind_camera"
    statuses[valid & (projected.depth_m > 0) & ~projected.in_bounds] = "outside_target_model"
    statuses[in_bounds] = "invalid_target_depth"
    checked = in_bounds & observed_valid
    statuses[checked & (residual > DEPTH_TOLERANCE_M)] = "behind_observed_surface"
    statuses[checked & (residual < -DEPTH_TOLERANCE_M)] = "front_of_observed_surface"
    consistent = checked & (np.abs(residual) <= DEPTH_TOLERANCE_M)
    statuses[consistent] = "depth_consistent"
    targets = np.full(count, -1, dtype=np.int64)
    for index in np.flatnonzero(in_bounds):
        targets[index] = target.samples.model_patch_id(*projected.pixels[index])
    corr = TokenCorrespondence(
        np.arange(count), targets, pixels, projected.pixels, points, consistent
    )
    plan = build_georeuse_transport_plan(corr)
    eligible = np.zeros(count, dtype=np.bool_)
    for decision in plan.decisions:
        if decision.reusable:
            eligible[decision.source_token_index] = True
        elif decision.action.value == "collision_recompute":
            statuses[decision.source_token_index] = "target_collision"
    return {
        "source_pixels": pixels,
        "target_pixels": projected.pixels,
        "targets": targets,
        "statuses": statuses,
        "eligible": eligible,
        "depth_residual_m": residual,
        "projected_in_bounds": in_bounds,
        "collision_count": plan.collision_recompute_count,
    }


def compare_features(source, target, mapping, candidates=(), attention=()):
    if source.ndim != 2 or target.shape != source.shape or len(source) != len(mapping["targets"]):
        raise ValueError("Feature camera/patch layout differs from mapping")
    candidates, attention = set(candidates), set(attention)
    if candidates & attention or any(
        type(i) is not int or not 0 <= i < len(source) for i in candidates | attention
    ):
        raise ValueError("Invalid official source footprint partition")
    rows = []
    for index in range(len(source)):
        destination = int(mapping["targets"][index])
        row = {
            "source_patch": index,
            "target_patch": destination if destination >= 0 else None,
            "status": str(mapping["statuses"][index]),
            "matched_eligible": bool(mapping["eligible"][index]),
            "pool": (
                "official_remaining_source_footprint"
                if index in candidates
                else "source_attention_excluded"
                if index in attention
                else "nonstatic_footprint"
            ),
            "depth_residual_m": (
                float(mapping["depth_residual_m"][index])
                if np.isfinite(mapping["depth_residual_m"][index])
                else None
            ),
        }
        if destination >= 0:
            row["model_pixel_shift"] = float(
                np.linalg.norm(mapping["target_pixels"][index] - mapping["source_pixels"][index])
            )
            row["moved_patch"] = index != destination
            row["geometry"] = feature_metrics(source[index], target[destination])
            row["same_index_control"] = feature_metrics(source[destination], target[destination])
            row["geometry_minus_control"] = {
                field: (
                    row["geometry"][field] - row["same_index_control"][field]
                    if row["geometry"][field] is not None
                    and row["same_index_control"][field] is not None
                    else None
                )
                for field in row["geometry"]
            }
        rows.append(row)
    return rows


def summarize(rows):
    result = {"source_patch_observations": len(rows), "statuses": {}}
    for row in rows:
        result["statuses"][row["status"]] = result["statuses"].get(row["status"], 0) + 1
    eligible = [row for row in rows if row["matched_eligible"]]
    result["matched_target_observations"] = len(eligible)
    result["moved_observations"] = sum(row["moved_patch"] for row in eligible)
    result["metrics"] = {}
    for field in ("cosine_distance", "relative_l2", "component_rmse"):
        known = [row for row in eligible if row["geometry_minus_control"][field] is not None]
        geom = np.array([row["geometry"][field] for row in known])
        ctrl = np.array([row["same_index_control"][field] for row in known])
        delta = geom - ctrl
        result["metrics"][field] = {
            "defined_pairs": len(known),
            "undefined_pairs": len(eligible) - len(known),
            "geometry_mean": float(geom.mean()) if len(geom) else None,
            "control_mean": float(ctrl.mean()) if len(ctrl) else None,
            "geometry_p95": float(np.quantile(geom, 0.95)) if len(geom) else None,
            "geometry_max": float(geom.max()) if len(geom) else None,
            "control_p95": float(np.quantile(ctrl, 0.95)) if len(ctrl) else None,
            "control_max": float(ctrl.max()) if len(ctrl) else None,
            "delta_mean": float(delta.mean()) if len(delta) else None,
            "delta_min": float(delta.min()) if len(delta) else None,
            "delta_max": float(delta.max()) if len(delta) else None,
            "geometry_better": int((delta < 0).sum()),
            "geometry_worse": int((delta > 0).sum()),
            "equal": int((delta == 0).sum()),
        }
    return result


def source_camera(frame, arrays, stream):
    origin = frame["model_sensor_origins"]["streams"][stream]
    if not origin["rgb"]["known"] or not origin["depth"]["known"]:
        raise ValueError("Unknown original model frame origin")
    state = origin["rgb"]["state_before"]
    if (
        any(
            state != origin[name][when]
            for name in ("rgb", "depth")
            for when in ("state_before", "state_after")
        )
        or origin["rgb"]["sample_sequence"] != origin["depth"]["sample_sequence"]
        or origin["rgb"]["render_sensor"] != origin["depth"]["render_sensor"]
    ):
        raise ValueError("Unstable or unpaired original model frame origin")
    if state["image_convention"] != "opengl":
        raise ValueError("Unsupported original model image convention")
    raw = arrays[f"model_raw_{stream}_rgb"]
    height, width, _ = raw.shape
    intrinsics, pose = sampled_calibration(state, CAMERAS[stream], width, height)
    bridge = CalibratedModelRegistration(
        CameraModelRegistration(width, height, True), intrinsics, "opengl"
    )
    depth = derived_metric_depth(
        arrays[f"model_raw_{stream}_normalized_depth"], state["depth_conversion"]
    )
    return bridge, pose, depth


def analyze(root, renderer_root, *, source_archive=None):
    root = Path(root).resolve()
    pins = loaded_pins(root, source_archive=source_archive)
    renderer = renderer_contract(renderer_root)
    _, frames = records(root, "frame_coherence.jsonl")
    _, slots = records(root, "cache_slots.jsonl")
    header, boundaries = records(root, "vision_boundaries.jsonl")
    if header["camera_order"] != list(CAMERAS) or header["patches_per_camera"] != 256:
        raise ValueError("Unsupported feature camera/patch ordering")
    joint = verify_join(root, frames, slots, boundaries)
    temporal = [
        json.loads(line) for line in (root / "temporal_frames.jsonl").read_text().splitlines()
    ]
    summarize_rows(temporal)
    selections = [json.loads(line) for line in (root / "selection.jsonl").read_text().splitlines()]
    if len(selections) != 2 * (len(frames) - 1):
        raise ValueError("Unexpected actual selection call count")
    summary = json.loads(next((root / "logs").glob("*-subset-summary.json")).read_text())
    if (
        (root / "exit_code.txt").read_text().strip() != "0"
        or summary["config"]["use_film"]
        or not summary["config"]["center_crop"]
        or summary["config"]["num_images_in_input"] != 2
        or summary["temporal_frame_protocol"] != "cache-epoch"
        or summary["georeuse_cache_mode"] != "off"
    ):
        raise ValueError("Unsupported run or conditioned vision backbone")
    all_rows, identity_controls = [], []
    previous = None
    for index, (frame, boundary) in enumerate(zip(frames, boundaries, strict=True)):
        if (frame["episode"], frame["query"]) != (0, index):
            raise ValueError("Only one consecutive episode is supported")
        arrays, tensors = verified_arrays(root, frame), load_tensors(root, boundary)
        check_query_input(temporal[index], frame, tensors)
        current = {stream: source_camera(frame, arrays, stream) for stream in CAMERAS}
        features = {
            name: tensors[name][0].float().numpy().astype(np.float64)
            for name in ("vision", "projected")
        }
        for camera_index, stream in enumerate(CAMERAS):
            bridge, pose, depth = current[stream]
            selfmap = correspondence(bridge, bridge, pose, pose, depth, depth)
            if not np.all(selfmap["eligible"]) or not np.array_equal(
                selfmap["targets"], np.arange(256)
            ):
                raise ValueError("Same-query registered identity control failed")
            identity_errors = {}
            for name in features:
                values = features[name][camera_index * 256 : (camera_index + 1) * 256]
                selfrows = compare_features(values, values, selfmap)
                if any(
                    row["geometry"]["component_rmse"] != 0
                    or (
                        row["geometry"]["cosine_distance"] is not None
                        and row["geometry"]["cosine_distance"] > 1e-12
                    )
                    for row in selfrows
                ):
                    raise ValueError("Self-query feature identity error is nonzero")
                identity_errors[name] = summarize(selfrows)
            identity_controls.append(
                {"query": index, "stream": stream, "pairs": 256, "feature_errors": identity_errors}
            )
            if previous is None:
                continue
            old_frame, old_current, old_features = previous
            if (
                frame["model_sensor_origins"]["reset_epoch"]
                != old_frame["model_sensor_origins"]["reset_epoch"]
            ):
                raise ValueError("Original model sensor reset epoch differs")
            old_bridge, old_pose, old_depth = old_current[stream]
            mapping = correspondence(old_bridge, bridge, old_pose, pose, old_depth, depth)
            selection = selections[2 * (index - 1) + camera_index]
            chosen = check_selection(selection, temporal[index], index, camera_index, stream)
            for name in features:
                a, b = (
                    old_features[name][camera_index * 256 : (camera_index + 1) * 256],
                    features[name][camera_index * 256 : (camera_index + 1) * 256],
                )
                compared = compare_features(
                    a, b, mapping, chosen["remaining_patch_ids"], chosen["top_attention_patch_ids"]
                )
                for row in compared:
                    row.update(
                        source_query=index - 1,
                        target_query=index,
                        stream=stream,
                        boundary=name,
                        source_feature_age_model_queries=1,
                    )
                all_rows.extend(compared)
        previous = frame, current, features
    groups = {}
    for stream in CAMERAS:
        for boundary in ("vision", "projected"):
            group = [
                row for row in all_rows if row["stream"] == stream and row["boundary"] == boundary
            ]
            groups[f"{stream}/{boundary}"] = summarize(group)
            for query in range(1, len(frames)):
                groups[f"{stream}/{boundary}/query-{query:02d}"] = summarize(
                    [row for row in group if row["target_query"] == query]
                )
            for pool in (
                "official_remaining_source_footprint",
                "source_attention_excluded",
                "nonstatic_footprint",
            ):
                groups[f"{stream}/{boundary}/{pool}"] = summarize(
                    [row for row in group if row["pool"] == pool]
                )
            for moved in (False, True):
                groups[f"{stream}/{boundary}/{'moved' if moved else 'same-index'}"] = summarize(
                    [row for row in group if row.get("moved_patch") is moved]
                )
    return {
        "run_root": str(root),
        "renderer": renderer,
        "loaded_pins": pins,
        "joint_queries": joint["queries"],
        "protocol": "static-world original MODEL QUERY patch-center feature discrepancies",
        "depth_tolerance_m": DEPTH_TOLERANCE_M,
        "identity_controls": identity_controls,
        "groups": groups,
        "pairs": all_rows,
        "neural_kv_error_measured": False,
        "intervention_supported": False,
        "limitations": [
            "Depth consistency is not visibility or dynamic-object correspondence proof.",
            "Point/nearest-depth/nearest-patch mapping is not exact receptive-field transport.",
            "Fresh vision/projector features are not aged decoder KV slots.",
            "No refreshed-geometry feature reference, neural safety, quality or speedup claim.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "renderer-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite feature discrepancy evidence")
    result = analyze(args.run_root, args.renderer_root, source_archive=args.source_archive)
    result["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["protocol_sha256"] = hashlib.sha256(
        Path(__file__).with_name("stage1_registered_feature_protocol_20261004.md").read_bytes()
    ).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        json.dumps(
            {key: value for key, value in result["groups"].items() if key.count("/") == 1}, indent=2
        )
    )


if __name__ == "__main__":
    main()
