"""Compare fixed-budget primary cache retention to an observed VLA-Cache run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from analysis.georeuse_wrist_value_shadow import EVIDENCE, ROOT, error_statistics, read_rows
from analysis.stage1_decoder_control_report import query_controls, verified_tensors
from analysis.stage1_decoder_shadow_report import source_address
from analysis.stage1_frame_coherence_report import verified_arrays
from analysis.stage1_registered_feature_report import check_selection, correspondence, source_camera
from analysis.stage1_registered_frame_audit import renderer_contract

PROTOCOL = ROOT / "analysis/georeuse_equal_budget_vla_cache_protocol_20261202.md"
RENDERER = ROOT / "artifacts/remote/stage1-renderer-ray-20261004-host81-gpu1-1453"
PRIMARY_IDS = set(range(1, 257))
ARMS = ("official", "age_only", "geometry_age")


def rank(pool, official, epochs, eligible=None):
    def priority(position):
        return eligible is not None and not eligible[position], -epochs[position], position not in official, position

    return set(sorted(pool, key=priority)[:len(official)])


def verify_array(root, pins, frame):
    pin = pins[frame["array_file"]]
    if pin["sha256"] != frame["array_sha256"] or (root / frame["array_file"]).stat().st_size != pin["bytes"]:
        raise ValueError("Frame metadata does not bind to the independent archive mirror")
    return verified_arrays(root, frame)


def bind_tensor(root, pins, record):
    pin = pins[record["tensor_file"]]
    if pin["sha256"] != record["tensor_sha256"] or (root / record["tensor_file"]).stat().st_size != pin["bytes"]:
        raise ValueError("Tensor metadata does not bind to the independent archive mirror")
    return verified_tensors(root, record)


def capture_frames(root, pins):
    cameras, frames = {}, read_rows(root, "frame_coherence.jsonl", pins)[1:]
    for q, row in enumerate(frames):
        if (row["episode"], row["query"], row["geometry_query"]) != (0, q, q):
            raise ValueError("Unexpected episode, geometry query or decoder query")
        if not all(row[key] for key in ("succeeded", "geometry_complete", "source_association_known")):
            raise ValueError("Incomplete archive frame association")
        camera = source_camera(row, verify_array(root, pins, row), "primary")
        bridge, pose, depth = camera
        identity = correspondence(bridge, bridge, pose, pose, depth, depth)
        if not np.all(identity["eligible"]) or not np.array_equal(identity["targets"], np.arange(256)):
            raise ValueError("Registration identity control failed")
        cameras[q] = camera
    return cameras, frames


def origin_epochs(query, pool, frames, rows, states, tensors):
    epochs = {}
    for pos in pool:
        epoch, camera, _ = source_address(rows[query]["before_provenance"][2][pos], pos, query)
        witnessed = rows[epoch]["after_provenance"][2][pos]
        if (
            camera != "primary"
            or witnessed["computation_query"] != epoch
            or witnessed["computation_position"] != pos
            or witnessed["unknown_reason"] is not None
            or witnessed["copies"]
            or frames[epoch]["model_sensor_origins"]["reset_epoch"] != frames[query]["model_sensor_origins"]["reset_epoch"]
        ):
            raise ValueError("Missing native origin on the current reset epoch")
        for kind in ("key", "value"):
            old = tensors[f"before_{kind}_2"][:, :, pos].contiguous().view(torch.int16)
            if not torch.equal(old, states[epoch][kind][:, :, pos].contiguous().view(torch.int16)):
                raise ValueError("Pre-write state differs from its witnessed computation bytes")
        epochs[pos] = epoch
    return epochs


def geometry_eligibility(cameras, query, epochs):
    target, target_pose, target_depth = cameras[query]
    maps = {}
    for epoch in sorted(set(epochs.values())):
        source, source_pose, source_depth = cameras[epoch]
        maps[epoch] = correspondence(source, target, source_pose, target_pose, source_depth, target_depth)
    return {
        pos: bool(maps[epoch]["eligible"][pos - 1] and maps[epoch]["targets"][pos - 1] == pos - 1)
        for pos, epoch in epochs.items()
    }


def score_pool(query, epochs, eligible, official, age_only, geometry_age, actual, fresh):
    rows = []
    for pos in sorted(epochs):
        selected = dict(zip(ARMS, (pos in official, pos in age_only, pos in geometry_age), strict=True))
        row = {"query": query, "position": pos, "age_queries": query - epochs[pos],
               "geometry_eligible": eligible[pos], "selected": selected}
        for kind in ("key", "value"):
            before = actual[f"before_{kind}_2"][:, :, pos].contiguous()
            if selected["official"]:
                after = actual[f"after_{kind}_2"][:, :, pos].contiguous()
                if not torch.equal(before.view(torch.int16), after.view(torch.int16)):
                    raise ValueError("Official retained bytes changed at the write boundary")
            reference = fresh[f"full_{kind}_2"][:, :, pos].double()
            norm = torch.linalg.vector_norm(reference).item()
            if norm == 0:
                raise ValueError("Undefined relative error at a candidate slot")
            row[f"{kind}_relative_l2"] = torch.linalg.vector_norm(before.double() - reference).item() / norm
        rows.append(row)
    return rows


def summarize(rows, queries):
    result = {}
    for arm in ARMS:
        selected = [r for r in rows if r["selected"][arm]]
        by_query = {
            q: {
                "count": len(current),
                "mean_key": float(np.mean([r["key_relative_l2"] for r in current])),
                "mean_value": float(np.mean([r["value_relative_l2"] for r in current])),
                "mean_age": float(np.mean([r["age_queries"] for r in current])),
                "geometry_ineligible": sum(not r["geometry_eligible"] for r in current),
                "different_from_official": sum(not r["selected"]["official"] for r in current),
            }
            for q in queries
            if (current := [r for r in selected if r["query"] == q])
        }
        if list(by_query) != list(queries):
            raise ValueError("A query was omitted from the fixed denominator")
        result[arm] = {
            "per_query": by_query, "retained": len(selected),
            "query_mean_key": float(np.mean([r["mean_key"] for r in by_query.values()])),
            "query_mean_value": float(np.mean([r["mean_value"] for r in by_query.values()])),
            "slot_key": error_statistics([r["key_relative_l2"] for r in selected]),
            "slot_value": error_statistics([r["value_relative_l2"] for r in selected]),
            "slot_age": error_statistics([r["age_queries"] for r in selected]),
        }
    return result


def timing(inputs):
    rows = []
    for pool, official, epochs, eligible in inputs:
        observations = {"age_only": [], "geometry_age": []}
        for block in range(64):
            arms = (("age_only", None), ("geometry_age", eligible))
            for arm, flags in arms if block % 2 == 0 else reversed(arms):
                start = perf_counter_ns()
                rank(pool, official, epochs, flags)
                elapsed = perf_counter_ns() - start
                if block >= 8:
                    observations[arm].append(elapsed / 1000)
        rows.append(observations)
    return {
        "scope": "CPU rank only, with provenance and geometry predicates precomputed",
        "unit": "microseconds per query", "pairs_per_query": 56,
        "query_samples": rows,
        "median_us": {arm: median(x for row in rows for x in row[arm]) for arm in ("age_only", "geometry_age")},
    }


def analyze(output):
    evidence = json.loads(EVIDENCE.read_bytes())
    root, pins = Path(evidence["local_root"]), evidence["mirror"]
    summary_path, = (root / "logs").glob("*-subset-summary.json")
    summary_raw = summary_path.read_bytes()
    if hashlib.sha256(summary_raw).hexdigest() != pins[str(summary_path.relative_to(root))]["sha256"]:
        raise ValueError("Unpinned policy summary")
    summary = json.loads(summary_raw)
    if (summary["use_vla_cache"], summary["georeuse_cache_mode"], summary["temporal_frame_protocol"]) != (True, "off", "cache-epoch"):
        raise ValueError("Unexpected comparator condition")
    if (summary["config"]["center_crop"], summary["config"]["use_film"], summary["config"]["num_images_in_input"]) != (True, False, 2):
        raise ValueError("Unexpected image or decoder conditioning")
    renderer_contract(RENDERER)
    cameras, frames = capture_frames(root, pins)
    original = [r for r in read_rows(root, "decoder_boundaries.jsonl", pins) if r["kind"] == "query"]
    fresh_records = read_rows(root, "decoder_boundaries_replays.jsonl", pins)
    temporal = read_rows(root, "temporal_frames.jsonl", pins)
    selections = read_rows(root, "selection.jsonl", pins)
    if not (len(original) == len(fresh_records) == len(frames) == len(temporal) == 10 and len(selections) == 18):
        raise ValueError("Unexpected archive length")
    states, scored, rank_inputs, controls = {}, [], [], []
    for q, (native_row, fresh_row) in enumerate(zip(original, fresh_records, strict=True)):
        if (
            native_row["query"] != q or fresh_row["query"] != q or temporal[q]["query_index"] != q
            or not native_row["succeeded"] or not fresh_row["succeeded"] or not temporal[q]["succeeded"]
            or fresh_row["capture_sha256"] != native_row["tensor_sha256"]
        ):
            raise ValueError("Missing same-query baseline or fresh reference")
        actual, fresh = bind_tensor(root, pins, native_row), bind_tensor(root, pins, fresh_row)
        check = query_controls(q, actual, fresh, before_layers=native_row["before_layers"])
        if not check["passed"]:
            raise ValueError("Full-fresh or conditioned-replay controls failed")
        controls.append(check)
        states[q] = {kind: actual[f"after_{kind}_2"] for kind in ("key", "value")}
        if q == 0:
            continue
        primary = check_selection(selections[2 * (q - 1)], temporal[q], q, 0, "primary")
        pool = set(primary["remaining_token_ids"])
        absent = set(range(1, 513)) - set(actual["cache_position"].tolist())
        official = absent & PRIMARY_IDS
        if not official or absent != official or not official <= pool <= PRIMARY_IDS:
            raise ValueError("Unexpected official layer-2 reuse footprint")
        epochs = origin_epochs(q, pool, frames, original, states, actual)
        eligible = geometry_eligibility(cameras, q, epochs)
        age_only = rank(pool, official, epochs)
        geometry_age = rank(pool, official, epochs, eligible)
        if len(official) != len(age_only) or len(age_only) != len(geometry_age):
            raise ValueError("Retention budgets differ")
        rank_inputs.append((pool, official, epochs, eligible))
        scored.extend(score_pool(q, epochs, eligible, official, age_only, geometry_age, actual, fresh))
    queries = range(1, 10)
    arms = summarize(scored, queries)
    if any(arm["retained"] != 603 for arm in arms.values()):
        raise ValueError("Unexpected comparator retention denominator")
    result = {
        "scope": "Fixed-budget open-loop primary layer-2 K/V replay on one archived LIBERO-Spatial episode",
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "evidence_manifest_sha256": hashlib.sha256(EVIDENCE.read_bytes()).hexdigest(),
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_run": str(root.relative_to(ROOT)), "queries": list(queries), "arms": arms,
        "rank_only_timing": timing(rank_inputs), "exact_replay_controls": controls, "rows": scored,
    }
    with output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    path = options.output.resolve()
    if not path.is_relative_to(ROOT / "runs"):
        parser.error("Output must be under project runs")
    analyze(path)
