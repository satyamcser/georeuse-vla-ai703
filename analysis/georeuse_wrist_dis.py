"""Replay wrist cache mappings against a published fast optical-flow baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from analysis.georeuse_equal_budget_vla_cache import RENDERER, bind_tensor, verify_array
from analysis.georeuse_wrist_value_shadow import EVIDENCE, ROOT, error_statistics, read_rows
from analysis.stage1_decoder_control_report import query_controls
from analysis.stage1_decoder_shadow_report import source_address
from analysis.stage1_registered_feature_report import correspondence, source_camera
from analysis.stage1_registered_frame_audit import renderer_contract

PROTOCOL = ROOT / "analysis/georeuse_wrist_dis_protocol_20261202.md"
PATCHES = 256
OFFSET = 257
IDENTITY = np.arange(PATCHES)
ARMS = ("same_position", "dis_fast", "geometry")


def dis_mapping(estimator, current, previous, current_layout, previous_layout):
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    flow = estimator.calc(current_gray, previous_gray, None)
    centers = np.asarray([current_layout.raw_patch_center(i) for i in range(PATCHES)], dtype=np.float32)
    x, y = centers.T
    delta = cv2.remap(flow, x[:, None].copy(), y[:, None].copy(), cv2.INTER_LINEAR)[:, 0]
    raw_sources = centers + delta
    indices, valid = IDENTITY.copy(), np.zeros(PATCHES, dtype=np.bool_)
    for i, (u, v) in enumerate(raw_sources):
        if not np.isfinite(u) or not np.isfinite(v):
            continue
        if (index := previous_layout.model_patch_id(*previous_layout.raw_to_model(u, v))) is not None:
            indices[i], valid[i] = index, True
    return indices, valid


def geometry_mapping(current, previous):
    target, target_pose, target_depth = current
    source, source_pose, source_depth = previous
    reverse = correspondence(target, source, target_pose, source_pose, target_depth, source_depth)
    valid = reverse["eligible"]
    return np.where(valid, reverse["targets"], IDENTITY), valid


def paired_measure(callbacks):
    first = {key: f() for key, f in callbacks.items()}
    elapsed = {key: [] for key in callbacks}
    keys = tuple(callbacks)
    for repeat in range(40):
        for key in (keys if repeat % 2 == 0 else keys[::-1]):
            start = perf_counter_ns()
            candidates = callbacks[key]()
            stop = perf_counter_ns()
            if any(not np.array_equal(a, b) for a, b in zip(candidates, first[key], strict=True)):
                raise ValueError("Nondeterministic patch assignment")
            if repeat >= 8:
                elapsed[key].append((stop - start) / 1_000_000)
    return first, elapsed


def summarize(rows):
    return {
        name: {
            "value_relative_l2": error_statistics([r[name]["value_relative_l2"] for r in rows]),
            "eligible": sum(r[name]["eligible"] for r in rows),
            "fallback": sum(not r[name]["eligible"] for r in rows),
            "moves": sum(r[name]["source"] != r["target"] for r in rows),
        }
        for name in ARMS
    }


def analyze(output):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    evidence = json.loads(EVIDENCE.read_bytes())
    root, pins = Path(evidence["local_root"]), evidence["mirror"]
    renderer_contract(RENDERER)
    frames = read_rows(root, "frame_coherence.jsonl", pins)[1:]
    captures = [r for r in read_rows(root, "decoder_boundaries.jsonl", pins) if r["kind"] == "query"]
    replays = read_rows(root, "decoder_boundaries_replays.jsonl", pins)
    if not len(frames) == len(captures) == len(replays) == 10:
        raise ValueError("Unexpected denominator")
    rgb, geometry = {}, {}
    for q, frame in enumerate(frames):
        if (frame["episode"], frame["query"], frame["geometry_query"]) != (0, q, q):
            raise ValueError("Unexpected camera frame identity")
        if not all(frame[key] for key in ("succeeded", "geometry_complete", "source_association_known")):
            raise ValueError("Missing frame evidence")
        arrays = verify_array(root, pins, frame)
        rgb[q] = arrays["model_raw_wrist_rgb"]
        geometry[q] = source_camera(frame, arrays, "wrist")
        centers = geometry[q][0].samples
        if rgb[q].dtype != np.uint8 or rgb[q].shape != (centers.raw_height, centers.raw_width, 3):
            raise ValueError("Unsupported wrist RGB representation")
        # Checks crop direction and model indexing without reading any cache error.
        identity, valid = geometry_mapping(geometry[q], geometry[q])
        if not valid.all() or not np.array_equal(identity, IDENTITY):
            raise ValueError("Registration identity control failed")
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    zero_flow, zero_valid = dis_mapping(dis, rgb[0], rgb[0], geometry[0][0].samples, geometry[0][0].samples)
    if not zero_valid.all() or not np.array_equal(zero_flow, IDENTITY):
        raise ValueError("DIS self-frame/crop control failed")

    prior, rows, timings, checks = None, [], {}, []
    for q, (actual_meta, fresh_meta) in enumerate(zip(captures, replays, strict=True)):
        if (
            actual_meta["query"] != q or fresh_meta["query"] != q
            or not actual_meta["succeeded"] or not fresh_meta["succeeded"]
            or fresh_meta["capture_sha256"] != actual_meta["tensor_sha256"]
        ):
            raise ValueError("Missing same-query fresh reference")
        actual, fresh = bind_tensor(root, pins, actual_meta), bind_tensor(root, pins, fresh_meta)
        checks.append(query_controls(q, actual, fresh, before_layers=actual_meta["before_layers"]))
        if not checks[-1]["passed"]:
            raise ValueError("Saved language-decoder replay control failed")
        current = actual["after_value_2"][:, :, OFFSET:OFFSET + PATCHES].contiguous()
        if q == 0:
            prior = current
            continue
        if frames[q]["model_sensor_origins"]["reset_epoch"] != frames[q - 1]["model_sensor_origins"]["reset_epoch"]:
            raise ValueError("A correspondence pair crosses a reset")
        expected = {(q - 1, "wrist", i) for i in range(PATCHES)}
        observed = {
            source_address(actual_meta["before_provenance"][2][pos], pos, q)
            for pos in range(OFFSET, OFFSET + PATCHES)
        }
        native = actual["before_value_2"][:, :, OFFSET:OFFSET + PATCHES].contiguous()
        if observed != expected or not torch.equal(prior.view(torch.int16), native.view(torch.int16)):
            raise ValueError("Wrist OLD cache was not all computed at the immediately prior query")
        prior = current
        maps, timings[q] = paired_measure({
            "dis_fast": lambda: dis_mapping(dis, rgb[q], rgb[q - 1], geometry[q][0].samples, geometry[q - 1][0].samples),
            "geometry": lambda: geometry_mapping(geometry[q], geometry[q - 1]),
        })
        maps["same_position"] = IDENTITY, np.ones(PATCHES, dtype=np.bool_)
        reference = fresh["full_value_2"][:, :, OFFSET:OFFSET + PATCHES].double()
        denom = torch.linalg.vector_norm(reference, dim=(0, 1, 3))
        if not bool((denom > 0).all()):
            raise ValueError("Undefined fresh reference norm")
        per_arm = {}
        for key, (indices, viable) in maps.items():
            predicted = native[:, :, indices].double()
            error = torch.linalg.vector_norm(predicted - reference, dim=(0, 1, 3)) / denom
            per_arm[key] = [
                {"source": int(s) + OFFSET, "eligible": bool(v), "value_relative_l2": float(e)}
                for s, v, e in zip(indices, viable, error.tolist(), strict=True)
            ]
        rows.extend(
            {"query": q, "target": i + OFFSET, **{key: arm[i] for key, arm in per_arm.items()}}
            for i in range(PATCHES)
        )
    moved = [r for r in rows if any(r[key]["source"] != r["target"] for key in ("dis_fast", "geometry"))]
    report = {
        "scope": "One historical episode, no action or policy comparison",
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "evidence_manifest_sha256": hashlib.sha256(EVIDENCE.read_bytes()).hexdigest(),
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_run": str(root.relative_to(ROOT)), "opencv_version": cv2.__version__,
        "all_targets": summarize(rows), "either_arm_moved": summarize(moved),
        "per_query": {q: summarize([r for r in rows if r["query"] == q]) for q in timings},
        "mapping_timing_ms": {
            name: error_statistics([x for q in timings.values() for x in q[name]])
            for name in ("dis_fast", "geometry")
        },
        "timing_samples_ms": timings, "exact_replay_controls": checks, "rows": rows,
    }
    with output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    path = options.output.resolve()
    if not path.is_relative_to(ROOT / "runs"):
        parser.error("Output must be under project runs")
    analyze(path)
