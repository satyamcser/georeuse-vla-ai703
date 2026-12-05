"""Compare served wrist value vectors with a saved fresh decoder prefix."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from analysis.geometry_defer_saved_replay import ROOT, STREAMS, replay
from analysis.stage1_decoder_control_report import query_controls, verified_tensors
from analysis.stage1_decoder_shadow_report import source_address
from analysis.stage1_frame_coherence_report import verified_arrays
from georeuse.adapters.libero import LiberoCameraSpec, observation_from_libero_mapping

EVIDENCE = ROOT / "analysis/stage1_decoder_evidence_verified_20261010.json"
PROTOCOL = ROOT / "analysis/georeuse_wrist_value_shadow_20261202.md"


def read_rows(root, name, pins):
    path = root / name
    raw = path.read_bytes()
    if pins[name] != {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}:
        raise ValueError(f"Archive mirror mismatch: {name}")
    return [json.loads(line) for line in raw.splitlines()]


def load_queries(root, pins):
    frames = read_rows(root, "frame_coherence.jsonl", pins)[1:]
    selections = collections.defaultdict(dict)
    for row in read_rows(root, "vla_cache_same_frame_geometry_trace.jsonl", pins):
        case = selections[row["query_index"]]
        if row["stream"] in case or row["status"] != "ok":
            raise ValueError("Invalid captured selection row")
        case[row["stream"]] = row["selection_summary"]
    queries = []
    for index, row in enumerate(frames):
        if (row["episode"], row["query"], row["geometry_query"]) != (0, index, index):
            raise ValueError("Saved frame chronology differs")
        if not all(row[key] for key in ("succeeded", "geometry_complete", "source_association_known")):
            raise ValueError("Incomplete saved frame")
        arrays = verified_arrays(root, row)
        views = {}
        for stream in STREAMS:
            keys = (f"geometry_{stream}_{field}" for field in ("rgb", "depth_m", "intrinsics", "world_from_camera"))
            views[stream] = observation_from_libero_mapping(arrays, LiberoCameraSpec(*keys), timestamp_s=float(index))
        queries.append((views, selections.pop(index, {})))
    if selections or len(queries) != 10:
        raise ValueError("Unexpected historical selection coverage")
    return queries, frames


def error_statistics(errors):
    return {"count": len(errors), "mean": float(np.mean(errors)), "median": float(np.median(errors)),
            "p95": float(np.quantile(errors, 0.95)), "max": float(np.max(errors)), "min": float(np.min(errors))}


def analyze(out):
    evidence = json.loads(EVIDENCE.read_bytes())
    root, pins = Path(evidence["local_root"]), evidence["mirror"]
    queries, frames = load_queries(root, pins)
    decisions, _ = replay(queries, out.with_suffix(".unused"), defer=True)
    schedule = [step for step in decisions if isinstance(step, list)]
    if len(schedule) != len(queries):
        raise ValueError("Missing per-query move schedule")
    original = {row["query"]: row for row in read_rows(root, "decoder_boundaries.jsonl", pins) if row["kind"] == "query"}
    controls = {row["query"]: row for row in read_rows(root, "decoder_boundaries_replays.jsonl", pins)}
    details, exclusions = [], []

    for query, moves in enumerate(schedule):
        if not moves:
            continue
        capture, prior, model_reference = original[query], original[query - 1], controls[query]
        if model_reference["capture_sha256"] != capture["tensor_sha256"] or not model_reference["succeeded"]:
            raise ValueError("Fresh reference does not bind to the selected query")
        for row in (capture, prior, model_reference):
            if row["tensor_sha256"] != pins[row["tensor_file"]]["sha256"]:
                raise ValueError("Tensor hash differs from the independent archive mirror")
        previous = verified_tensors(root, prior)["after_value_2"]
        native, fresh = verified_tensors(root, capture), verified_tensors(root, model_reference)
        if not query_controls(query, native, fresh, before_layers=3)["passed"]:
            raise ValueError("Saved decoder replay control failed")
        slots = capture["before_provenance"][2]
        before, full = native["before_value_2"], fresh["full_value_2"]
        if len({move.target_token_id for move in moves}) != len(moves):
            raise ValueError("Selected moves collide at a target")
        same_reset = frames[query - 1]["model_sensor_origins"]["reset_epoch"] == frames[query]["model_sensor_origins"]["reset_epoch"]
        for move in moves:
            src, dst = move.source_token_id, move.target_token_id
            row = {"query": query, "source": src, "target": dst}
            addresses = [source_address(slots[position], position, query) for position in (src, dst)]
            if not same_reset or any((epoch, camera) != (query - 1, "wrist") for epoch, camera, _ in addresses):
                exclusions.append({**row, "reason": "not two previous-query native wrist values in one reset epoch"})
                continue
            if not all(torch.equal(before[:, :, i].view(torch.int16), previous[:, :, i].view(torch.int16)) for i in (src, dst)):
                raise ValueError("Old cache differs from the witnessed previous computation")
            target = full[:, :, dst].double()
            scale = torch.linalg.vector_norm(target).item()
            if not scale:
                exclusions.append({**row, "reason": "zero fresh target norm"})
                continue
            identity = torch.linalg.vector_norm(before[:, :, dst].double() - target).item() / scale
            transported = torch.linalg.vector_norm(before[:, :, src].double() - target).item() / scale
            details.append({**row, "same_position": identity, "transport": transported,
                            "transport_minus_same_position": transported - identity})
    if not details:
        raise ValueError("No eligible selected wrist moves")
    effects = [row["transport_minus_same_position"] for row in details]
    result = {
        "scope": "Historical value-only counterfactual at selected cache addresses, not an action reference",
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), "run": str(root.relative_to(ROOT)),
        "move_counts_by_query": [len(group) for group in schedule], "rows": details, "exclusions": exclusions,
        "same_position_relative_l2": error_statistics([row["same_position"] for row in details]),
        "transport_relative_l2": error_statistics([row["transport"] for row in details]),
        "paired_relative_l2_change": error_statistics(effects),
        "improved": sum(x < 0 for x in effects), "regressed": sum(x > 0 for x in effects),
        "ties": sum(x == 0 for x in effects),
    }
    with out.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"{len(details)} eligible wrist moves: {result['improved']} improved, {result['regressed']} regressed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(ROOT / "runs"):
        parser.error("Output must be in the project runs directory")
    analyze(out)
