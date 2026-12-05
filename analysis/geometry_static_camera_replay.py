"""Paired CPU replay: eager correspondence vs default-off static-camera short-circuit.

Uses the hash-verified ten-query dual-camera capture already used by
`geometry_defer_saved_replay`. Rendering, capture, model and CUDA are excluded:
only the tracer's geometry work after capture is timed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np

from analysis.geometry_defer_saved_replay import RUN, ReplayTracer, load_queries
from georeuse.experiments import vla_cache_rollout_geometry as rollout
from georeuse.experiments.libero_correspondence import summarize_token_correspondence
from georeuse.geometry import projection
from georeuse.policy import WristRiskPolicy
from georeuse.types import TokenGrid

ROOT = Path(__file__).resolve().parents[1]
GRID = TokenGrid(16, 16, 256, 256)
TOLERANCE_M = 0.03
WARMUP_PAIRS = 12
MEASURED_PAIRS = 60


class StaticReplayTracer(ReplayTracer):
    def __init__(self, queries, output, *, short_circuit):
        super().__init__(queries, output, defer=False)
        self.static_camera_short_circuit = short_circuit
        self.timing_rows = []

    def after_get_action(self):
        self.timing_rows.append(dict(self._current_timing))
        super().after_get_action()


def replay(queries, output, *, short_circuit):
    tracer = StaticReplayTracer(queries, output, short_circuit=short_circuit)
    policy = WristRiskPolicy()
    actions, metrics = [], []
    for frames, selections in queries:
        tracer.before_get_action()
        for stream, selection in selections.items():
            tracer.on_selection(selection)
            tokens = tracer.risk_aware_kv_transport_target_filtered_token_ids(selection, policy)
            decision = tracer._pending_wrist_risk_decisions.get(stream)
            join = tracer._current_geometry_joins.get(stream)
            actions.append({
                "stream": stream,
                "token_ids": tokens,
                "use_georeuse": None if decision is None else decision.use_georeuse,
                "reason": None if decision is None else decision.reason,
                "plan_actions": None if join is None else [
                    (d.source_token_index, d.target_token_index, d.action.value)
                    for d in join.plan.decisions
                ],
            })
            metrics.append(None if decision is None else decision.metrics)
        actions.append({"kv_moves": [asdict(m) for m in tracer.drain_pending_kv_moves()]})
        tracer.after_get_action()
    return actions, metrics, tracer


def max_metric_delta(left, right):
    worst = {}
    for a, b in zip(left, right, strict=True):
        if a is None or b is None:
            continue
        for key in a:
            worst[key] = max(worst.get(key, 0.0), abs(float(a[key]) - float(b[key])))
    return worst


def all_pairs_equal_masks(queries):
    """Compare valid masks and target tokens for every saved static pair, not only selected ones."""
    rows = []
    for (prev, _), (cur, _) in zip(queries, queries[1:]):
        for stream in ("primary", "wrist"):
            static = projection.camera_is_static(prev[stream], cur[stream], atol=0.0)
            eager = projection.correspond_tokens(
                prev[stream], cur[stream], GRID, GRID, target_depth_tolerance_m=TOLERANCE_M
            )
            row = {"stream": stream, "static": static,
                   "eager_valid": int(eager.valid_mask.sum())}
            if static:
                fast = projection.correspond_tokens_static_camera(
                    prev[stream], cur[stream], GRID, GRID, target_depth_tolerance_m=TOLERANCE_M
                )
                row.update(
                    valid_mask_equal=bool(np.array_equal(eager.valid_mask, fast.valid_mask)),
                    target_tokens_equal=bool(
                        np.array_equal(eager.target_token_indices, fast.target_token_indices)
                    ),
                    world_points_bitwise_equal=bool(
                        eager.world_points_m.tobytes() == fast.world_points_m.tobytes()
                    ),
                    max_target_pixel_abs_diff=float(np.nanmax(
                        np.abs(eager.target_pixels - fast.target_pixels)
                    )),
                    summary_eager=asdict(summarize_token_correspondence(eager)),
                    summary_fast=asdict(summarize_token_correspondence(fast)),
                )
            rows.append(row)
    return rows


def isolated_correspondence_timing(queries, pairs=MEASURED_PAIRS):
    """Time only the primary-camera correspondence call, eager vs short-circuit."""
    primary = [(p["primary"], c["primary"]) for (p, _), (c, _) in zip(queries, queries[1:])]
    if not all(projection.camera_is_static(a, b) for a, b in primary):
        raise ValueError("Primary camera unexpectedly moved in saved replay")

    def eager():
        for a, b in primary:
            projection.correspond_tokens(a, b, GRID, GRID, target_depth_tolerance_m=TOLERANCE_M)

    def fast():
        for a, b in primary:
            if projection.camera_is_static(a, b):
                projection.correspond_tokens_static_camera(
                    a, b, GRID, GRID, target_depth_tolerance_m=TOLERANCE_M
                )

    samples = [[], []]
    for block in range(WARMUP_PAIRS + pairs):
        for slot in ((0, 1) if block % 2 == 0 else (1, 0)):
            start = perf_counter_ns()
            (eager if slot == 0 else fast)()
            if block >= WARMUP_PAIRS:
                samples[slot].append((perf_counter_ns() - start) / len(primary) / 1e6)
    return samples


def describe(samples):
    ordered = sorted(samples)
    return {"n": len(samples), "mean": mean(samples), "median": median(samples),
            "p05": ordered[int(0.05 * (len(ordered) - 1))],
            "p95": ordered[int(0.95 * (len(ordered) - 1))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(ROOT / "runs"):
        parser.error("Output must be under project runs")
    queries = load_queries()
    scratch = output.with_suffix(".unused")

    eager_actions, eager_metrics, eager_tracer = replay(queries, scratch, short_circuit=False)
    fast_actions, fast_metrics, fast_tracer = replay(queries, scratch, short_circuit=True)
    decisions_equal = eager_actions == fast_actions
    if not decisions_equal:
        raise ValueError("Short-circuit changed token ids, risk decisions, plans or KV moves")
    short_circuit_counts = {
        key: sum(int(row.get(key, 0)) for row in fast_tracer.timing_rows)
        for key in ("static_camera_short_circuit_primary_count",
                    "static_camera_short_circuit_wrist_count")
    }

    samples = [[], []]
    for block in range(WARMUP_PAIRS + MEASURED_PAIRS):
        for slot in ((0, 1) if block % 2 == 0 else (1, 0)):
            start = perf_counter_ns()
            replay(queries, scratch, short_circuit=bool(slot))
            if block >= WARMUP_PAIRS:
                samples[slot].append((perf_counter_ns() - start) / len(queries) / 1e6)
    deltas = [new - old for old, new in zip(*samples, strict=True)]
    iso = isolated_correspondence_timing(queries)
    iso_deltas = [new - old for old, new in zip(*iso, strict=True)]

    payload = {
        "scope": (
            "CPU replay on hash-verified saved frames from "
            f"{RUN.relative_to(ROOT)}. Rendering, forced camera refresh, depth "
            "conversion, capture, model and CUDA are excluded."
        ),
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "source_sha256": {
            name: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
            for name, mod in (("projection", projection), ("tracer", rollout))
        } | {"script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "queries": len(queries),
        "selections": sum(len(s) for _, s in queries),
        "decisions_equal": decisions_equal,
        "short_circuit_counts": short_circuit_counts,
        "max_wrist_risk_metric_abs_delta": max_metric_delta(eager_metrics, fast_metrics),
        "per_pair_mask_checks": all_pairs_equal_masks(queries),
        "tracer_replay_ms_per_query": {
            "warmup_pairs": WARMUP_PAIRS, "measured_pairs": MEASURED_PAIRS,
            "order": "alternating (eager,fast)/(fast,eager) per block",
            "eager": describe(samples[0]), "short_circuit": describe(samples[1]),
            "paired_delta": describe(deltas),
            "eager_samples": samples[0], "short_circuit_samples": samples[1],
        },
        "isolated_primary_correspondence_ms_per_call": {
            "eager": describe(iso[0]), "short_circuit": describe(iso[1]),
            "paired_delta": describe(iso_deltas),
        },
    }
    with output.open("x") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(json.dumps({k: payload[k] for k in (
        "decisions_equal", "short_circuit_counts", "max_wrist_risk_metric_abs_delta")}, indent=1))
    for key in ("tracer_replay_ms_per_query", "isolated_primary_correspondence_ms_per_call"):
        print(key, {k: v for k, v in payload[key].items() if not k.endswith("samples")})


if __name__ == "__main__":
    main()
