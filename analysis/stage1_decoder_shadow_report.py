"""Registered OLD layer-2 value discrepancies using witnessed computation epochs."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from analysis.stage1_decoder_control_report import analyze as control_analysis
from analysis.stage1_decoder_control_report import digest, verified_tensors
from analysis.stage1_frame_coherence_report import verified_arrays
from analysis.stage1_joint_capture_report import records
from analysis.stage1_registered_feature_report import (
    correspondence,
    feature_metrics,
    source_camera,
)
from analysis.stage1_registered_frame_audit import renderer_contract


def source_address(slot, position, query):
    frame = slot["frame"]
    if (
        slot["unknown_reason"] is not None
        or slot["copies"]
        or slot["computation_position"] != position
        or type(slot["computation_query"]) is not int
        or not 0 <= slot["computation_query"] < query
        or frame is None
    ):
        raise ValueError("Unsupported OLD source provenance or position transport")
    camera = "primary" if 1 <= position <= 256 else "wrist" if 257 <= position <= 512 else None
    if (
        camera is None
        or frame["camera"] != camera
        or frame["episode"] != 0
        or frame["query"] != slot["computation_query"]
        or frame["reference"]
        != f"cache_slots.jsonl#episode=0&query={frame['query']}&camera={camera}"
    ):
        raise ValueError("OLD source camera/frame does not agree with token address")
    return frame["query"], camera, position - (1 if camera == "primary" else 257)


def reject_mixed_epoch_collisions(rows):
    counts = collections.Counter(
        (r["query"], r["camera"], r["target_position"]) for r in rows if r["eligible"]
    )
    for row in rows:
        if row["eligible"] and counts[(row["query"], row["camera"], row["target_position"])] > 1:
            row["eligible"] = False
            row["status"] = "mixed_epoch_target_collision"


def metric_summary(rows, field):
    values = [r[field] for r in rows if field in r]
    result = {"observations": len(values), "metrics": {}}
    for name in ("relative_l2", "cosine_distance", "component_rmse"):
        known = np.array([v[name] for v in values if v[name] is not None])
        result["metrics"][name] = {
            "defined": len(known),
            "undefined": len(values) - len(known),
            "mean": float(known.mean()) if len(known) else None,
            "p95": float(np.quantile(known, 0.95)) if len(known) else None,
            "max": float(known.max()) if len(known) else None,
        }
    return result


def require_controls(controls):
    if not controls["exact_controls_passed"] or not controls["reference_actions_images_passed"]:
        raise ValueError("Exact replay and association controls must pass before interpretation")


def analyze(root, reference_root, source_archive, renderer_root):
    import torch

    root = Path(root).resolve()
    controls = control_analysis(root, reference_root, source_archive)
    require_controls(controls)
    summary_paths = list((root / "logs").glob("*-subset-summary.json"))
    if len(summary_paths) != 1:
        raise ValueError("Expected one run summary")
    summary = json.loads(summary_paths[0].read_text())
    if (
        summary["config"]["use_film"]
        or not summary["config"]["center_crop"]
        or summary["config"]["num_images_in_input"] != 2
        or summary["temporal_frame_protocol"] != "cache-epoch"
        or summary["georeuse_cache_mode"] != "off"
    ):
        raise ValueError("Unsupported decoder/frame conditioning or camera preprocessing")
    renderer = renderer_contract(renderer_root)
    _, decoder_rows = records(root, "decoder_boundaries.jsonl")
    captures = [r for r in decoder_rows if r["kind"] == "query"]
    replays = [json.loads(line) for line in (root / "decoder_boundaries_replays.jsonl").open()]
    _, frames = records(root, "frame_coherence.jsonl")
    cameras, identity_controls = {}, []
    for frame in frames:
        arrays = verified_arrays(root, frame)
        for stream in ("primary", "wrist"):
            cameras[frame["query"], stream] = source_camera(frame, arrays, stream)
            bridge, pose, depth = cameras[frame["query"], stream]
            mapping = correspondence(bridge, bridge, pose, pose, depth, depth)
            if not np.all(mapping["eligible"]) or not np.array_equal(
                mapping["targets"], np.arange(256)
            ):
                raise ValueError("Same-query registered identity control failed")
            identity_controls.append(
                {"query": frame["query"], "camera": stream, "exact_pairs": 256}
            )
    source_states = {}
    for capture in captures:
        actual = verified_tensors(root, capture)
        source_states[capture["query"]] = {
            kind: actual[f"after_{kind}_2"].clone() for kind in ("key", "value")
        }
    candidates, forwarded = [], []
    source_witnesses = 0
    retained_text = 0
    for query, (capture, replay) in enumerate(zip(captures, replays, strict=True)):
        actual, private = verified_tensors(root, capture), verified_tensors(root, replay)
        positions = set(actual["cache_position"].tolist())
        if query == 0:
            continue
        for local, position in enumerate(actual["cache_position"].tolist()):
            camera = (
                "primary"
                if 1 <= position <= 256
                else "wrist"
                if 257 <= position <= 512
                else "nonvisual"
            )
            forwarded.append(
                {
                    "query": query,
                    "position": position,
                    "camera": camera,
                    "conditioning": "actual_cache_conditioned_output_vs_full_fresh_prefix",
                    "error": feature_metrics(
                        actual["boundary_output"][0, local].double().numpy(),
                        private["full_hidden_2"][0, position].double().numpy(),
                    ),
                }
            )
        mapping_cache = {}
        for position, slot in enumerate(capture["before_provenance"][2]):
            if position in positions:
                continue
            if slot["frame"] is None:
                retained_text += 1
                continue
            source_query, camera, patch = source_address(slot, position, query)
            origin = captures[source_query]["after_provenance"][2][position]
            if (
                origin["computation_query"] != source_query
                or origin["computation_position"] != position
                or origin["unknown_reason"] is not None
                or frames[source_query]["model_sensor_origins"]["reset_epoch"]
                != frames[query]["model_sensor_origins"]["reset_epoch"]
            ):
                raise ValueError("Source computation or environment reset epoch is incompatible")
            for kind in ("key", "value"):
                if not torch.equal(
                    actual[f"before_{kind}_2"][:, :, position],
                    source_states[source_query][kind][:, :, position],
                ):
                    raise ValueError("OLD state differs from its witnessed original computation")
                if not torch.equal(
                    actual[f"before_{kind}_2"][:, :, position],
                    actual[f"after_{kind}_2"][:, :, position],
                ):
                    raise ValueError("Supposed unforwarded OLD state was modified")
            source_witnesses += 1
            pair = source_query, camera
            if pair not in mapping_cache:
                old_bridge, old_pose, old_depth = cameras[pair]
                bridge, pose, depth = cameras[query, camera]
                mapping_cache[pair] = correspondence(
                    old_bridge, bridge, old_pose, pose, old_depth, depth
                )
            mapping = mapping_cache[pair]
            target_patch = int(mapping["targets"][patch])
            target_position = (
                target_patch + (1 if camera == "primary" else 257) if target_patch >= 0 else None
            )
            residual = mapping["depth_residual_m"][patch]
            candidates.append(
                {
                    "query": query,
                    "source_query": source_query,
                    "source_age_queries": query - source_query,
                    "camera": camera,
                    "source_position": position,
                    "source_patch": patch,
                    "target_position": target_position,
                    "target_patch": target_patch if target_patch >= 0 else None,
                    "eligible": bool(mapping["eligible"][patch]),
                    "status": str(mapping["statuses"][patch]),
                    "source_conditioning": (
                        "actual_cached_layer2_state_at_original_computation_epoch"
                    ),
                    "target_conditioning": "full_fresh_unpruned_prefix_on_current_dense_inputs",
                    "depth_residual_m": float(residual) if np.isfinite(residual) else None,
                    "target_was_forwarded": target_position in positions
                    if target_position is not None
                    else None,
                }
            )
        reject_mixed_epoch_collisions(candidates)
        for row in candidates:
            if row["query"] != query or not row["eligible"]:
                continue
            position, target = row["source_position"], row["target_position"]
            old = actual["before_value_2"][:, :, position].double().numpy().ravel()
            row["value_error"] = feature_metrics(
                old, private["full_value_2"][:, :, target].double().numpy().ravel()
            )
            row["same_source_position_value_error"] = feature_metrics(
                old, private["full_value_2"][:, :, position].double().numpy().ravel()
            )
            if position == target:
                row["native_same_position_key_error"] = feature_metrics(
                    actual["before_key_2"][:, :, position].double().numpy().ravel(),
                    private["full_key_2"][:, :, target].double().numpy().ravel(),
                )
            else:
                row["moved_key_error_unknown_reason"] = "RoPE positional rebasing not validated"
    summaries = {}
    for camera in ("primary", "wrist"):
        rows = [r for r in candidates if r["camera"] == camera]
        eligible = [r for r in rows if r["eligible"]]
        summaries[camera] = {
            "old_visual_slot_observations": len(rows),
            "registered_eligible": len(eligible),
            "statuses": dict(collections.Counter(r["status"] for r in rows)),
            "source_ages_queries": dict(collections.Counter(r["source_age_queries"] for r in rows)),
            "matched_ages_queries": dict(
                collections.Counter(r["source_age_queries"] for r in eligible)
            ),
            "moved_matches": sum(r["source_position"] != r["target_position"] for r in eligible),
            "value_error": metric_summary(eligible, "value_error"),
            "same_source_position_value_error": metric_summary(
                eligible, "same_source_position_value_error"
            ),
            "native_same_position_key_error": metric_summary(
                eligible, "native_same_position_key_error"
            ),
            "forwarded_hidden_error": metric_summary(
                [r for r in forwarded if r["camera"] == camera], "error"
            ),
            "age_strata": {
                str(age): metric_summary(
                    [r for r in eligible if r["source_age_queries"] == age], "value_error"
                )
                for age in sorted({r["source_age_queries"] for r in eligible})
            },
            "query_strata": {
                str(query): metric_summary(
                    [r for r in eligible if r["query"] == query], "value_error"
                )
                for query in range(1, 10)
            },
        }
    return {
        "controls": controls,
        "renderer": renderer,
        "identity_controls": identity_controls,
        "source_state_and_retention_witnesses": source_witnesses,
        "excluded_retained_nonvisual_observations": retained_text,
        "candidates": candidates,
        "forwarded": forwarded,
        "camera_summaries": summaries,
        "registered_value_errors_measured": True,
        "moved_registered_key_errors_measured": False,
        "intervention_supported": False,
        "full_model_or_action_reference": False,
        "limitations": [
            "Static-world patch-center registration; dynamic identity and visibility "
            "remain unproved.",
            "Current reference is an unpruned prefix, not full-model or action output.",
            "Actual aged source states retain their original sparse/context conditioning.",
            "Moved keys require separately validated RoPE rebasing; their errors remain unknown.",
            "Same-source-position values use a different target address and are not "
            "an intervention control.",
            "Observations repeat slots across queries; no unique-token, FLOPs, safety "
            "or speedup claim.",
            "No policy modification, expanded-pool evaluation, or threshold tuning was performed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "reference-root", "source-archive", "renderer-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite decoder shadow evidence")
    report = analyze(args.run_root, args.reference_root, args.source_archive, args.renderer_root)
    report["analyzer_sha256"] = digest(__file__)
    with args.output.open("x") as sink:
        json.dump(report, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")
    print(json.dumps(report["camera_summaries"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
