"""Analyze witnessed sampling origins; ages are not calibrated ray validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from analysis.stage1_frame_coherence_report import analyze as analyze_coherence
from georeuse.experiments.frame_coherence_capture import CAMERAS


def paired_origin(model, fresh, model_context, fresh_context):
    fresh_depth_known = bool(fresh["depth"].get("known"))
    fresh_pair = (fresh["rgb"], fresh["depth"]) if fresh_depth_known else (fresh["rgb"],)
    origins = (model["rgb"], model["depth"], *fresh_pair)
    if not all(origin.get("known") for origin in origins):
        return {"known": False, "reason": "unknown_sensor_lineage"}
    for context, pair in ((model_context, origins[:2]), (fresh_context, fresh_pair)):
        for origin in pair:
            for state in (origin["state_before"], origin["state_after"]):
                if any(state[key] != context[key] for key in ("environment", "reset_epoch")):
                    raise ValueError("Sensor origin belongs to another environment/reset epoch")
        if len(pair) == 2 and (
            pair[0]["sample_sequence"] != pair[1]["sample_sequence"]
            or pair[0]["render_sensor"] != pair[1]["render_sensor"]
            or pair[0]["state_before"] != pair[1]["state_before"]
            or pair[0]["state_after"] != pair[1]["state_after"]
        ):
            raise ValueError("RGB and depth do not share the same witnessed render origin")
    for origin in origins:
        if origin["state_before"] != origin["state_after"]:
            return {"known": False, "reason": "state_changed_during_sensor_call"}
    before, after = model["rgb"]["state_before"], fresh["rgb"]["state_before"]
    values = [
        float(before["time"]),
        float(after["time"]),
        float(model_context["lookup_state"]["time"]),
        float(fresh_context["lookup_state"]["time"]),
    ]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Nonfinite sensor timestamp")
    source, target, preparation, geometry = values
    if preparation < source - 1e-10 or geometry < target - 1e-10 or target < source - 1e-10:
        raise ValueError("Negative witnessed sampling age")
    if before["depth_conversion"] != after["depth_conversion"]:
        return {"known": False, "reason": "depth_conversion_changed_between_origins"}
    camera = model["rgb"]["render_sensor"].removesuffix("_image")
    if camera != fresh["rgb"]["render_sensor"].removesuffix("_image"):
        raise ValueError("Camera identity changed between origins")
    index_a = before["camera_names"].index(camera)
    index_b = after["camera_names"].index(camera)
    position_a = np.asarray(before["cam_xpos"][index_a], dtype=np.float64)
    position_b = np.asarray(after["cam_xpos"][index_b], dtype=np.float64)
    rotation_a = np.asarray(before["cam_xmat"][index_a], dtype=np.float64).reshape(3, 3)
    rotation_b = np.asarray(after["cam_xmat"][index_b], dtype=np.float64).reshape(3, 3)
    if not all(
        np.all(np.isfinite(value)) for value in (position_a, position_b, rotation_a, rotation_b)
    ):
        raise ValueError("Nonfinite sampled camera pose")
    cosine = (np.trace(rotation_a.T @ rotation_b) - 1.0) / 2.0
    return {
        "known": True,
        "model_normalized_depth_lineage_known": True,
        "fresh_metric_depth_lineage_known": fresh_depth_known,
        "fresh_metric_depth_unknown_reason": fresh["depth"].get("reason"),
        "camera": camera,
        "source_sample_time_s": source,
        "fresh_sample_time_s": target,
        "preparation_time_s": preparation,
        "raw_age_at_preparation_ms": (preparation - source) * 1000.0,
        "raw_to_fresh_sampling_gap_ms": (target - source) * 1000.0,
        "fresh_age_at_geometry_lookup_ms": (geometry - target) * 1000.0,
        "source_sample_sequence": model["rgb"]["sample_sequence"],
        "fresh_sample_sequence": fresh["rgb"]["sample_sequence"],
        "camera_position_change_m": float(np.linalg.norm(position_b - position_a)),
        "camera_rotation_change_rad": float(np.arccos(np.clip(cosine, -1.0, 1.0))),
        "image_convention": before["image_convention"],
        "depth_conversion_unchanged": True,
        "physical_registration_validated": False,
    }


def analyze(root, reference_root=None):
    root = Path(root).resolve()
    result = analyze_coherence(root, reference_root)
    records = [
        json.loads(line) for line in (root / "frame_coherence.jsonl").read_text().splitlines()
    ]
    samples = []
    for row in records[1:]:
        if not row["source_association_known"]:
            raise ValueError("Query is not bound to its prepared raw observations")
        for stream in CAMERAS:
            model = row["model_sensor_origins"]
            geometry = row["geometry_sensor_origins"][stream]
            sample = paired_origin(
                model["streams"][stream], geometry["origins"], model, geometry["context"]
            )
            samples.append(
                {"episode": row["episode"], "query": row["query"], "stream": stream, **sample}
            )
    summaries = list((root / "logs").glob("*-subset-summary.json"))
    if len(summaries) != 1:
        raise ValueError("Expected one diagnostic episode summary")
    summary = json.loads(summaries[0].read_text())
    if (
        summary["georeuse_cache_mode"] != "off"
        or summary["temporal_frame_protocol"] != "cache-epoch"
        or summary["sensor_origin_trace"] is None
    ):
        raise ValueError("Unexpected sensor-origin diagnostic protocol")
    result["total_episodes"] = summary["total_episodes"]
    result["total_successes"] = summary["total_successes"]
    result["origin_samples"] = samples
    result["known_rgb_origin_pairs"] = sum(sample["known"] for sample in samples)
    result["known_paired_sensor_origins"] = sum(
        sample["known"] and sample["fresh_metric_depth_lineage_known"] for sample in samples
    )
    result["origin_statistics"] = {}
    for stream in CAMERAS:
        known = [sample for sample in samples if sample["stream"] == stream and sample["known"]]
        statistics = {"known_samples": len(known), "total_samples": result["queries"]}
        for field in (
            "raw_age_at_preparation_ms",
            "raw_to_fresh_sampling_gap_ms",
            "fresh_age_at_geometry_lookup_ms",
            "camera_position_change_m",
            "camera_rotation_change_rad",
        ):
            values = [sample[field] for sample in known]
            statistics[field] = (
                {"min": min(values), "mean": float(np.mean(values)), "max": max(values)}
                if values
                else None
            )
        result["origin_statistics"][stream] = statistics
    result["limitations"] += [
        "Sampling age is simulation time from witnessed sensor calls, not wall-clock latency.",
        "Sample-time camera poses do not validate the OpenGL/CV calibrated pixel/ray bridge.",
        "No claim that sampling lag alone explains every RGB or depth difference.",
        "Historical feature tensors cannot acquire new sample-pose provenance retroactively.",
        "RGB origin ages do not prove lineage of converted metric-depth arrays.",
        "Deterministic repeated action hashes are not independent quality trials.",
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run_root, args.reference_root)
    result["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in ("observations", "origin_samples")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
