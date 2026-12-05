"""Paired CPU replay on captured metric-depth and camera-pose arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from analysis.stage1_frame_coherence_report import verified_arrays
from georeuse.adapters.libero import LiberoCameraSpec, observation_from_libero_mapping
from georeuse.experiments import vla_cache_rollout_geometry as rollout
from georeuse.policy import WristRiskPolicy

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528"
STREAMS = ("primary", "wrist")


def load_queries():
    rows = [json.loads(line) for line in (RUN / "frame_coherence.jsonl").read_text().splitlines()]
    selected = {}
    path = RUN / "vla_cache_same_frame_geometry_trace.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        query, stream = row["query_index"], row["stream"]
        selections = selected.setdefault(query, {})
        if stream in selections or row["status"] != "ok":
            raise ValueError("Unexpected archived selection scope")
        selections[stream] = row["selection_summary"]
    queries = []
    for index, row in enumerate(rows[1:]):
        if (row["episode"], row["query"], row["geometry_query"]) != (0, index, index):
            raise ValueError("Nonconsecutive frame identities")
        if not all(row[flag] for flag in ("succeeded", "geometry_complete", "source_association_known")):
            raise ValueError("Incomplete saved query")
        arrays = verified_arrays(RUN, row)
        frames = {}
        for stream in STREAMS:
            rgb, depth, intrinsics, pose = (
                f"geometry_{stream}_{name}"
                for name in ("rgb", "depth_m", "intrinsics", "world_from_camera")
            )
            frames[stream] = observation_from_libero_mapping(
                arrays, LiberoCameraSpec(rgb, depth, intrinsics, pose), timestamp_s=float(index)
            )
        queries.append((frames, selected.pop(index, {})))
    if selected or len(queries) != 10 or sum(len(s) for _, s in queries) != 18:
        raise ValueError("Unexpected saved query/selection denominator")
    return queries


class ReplayTracer(rollout.SameFrameGeometryTracer):
    def __init__(self, queries, output, *, defer):
        super().__init__(trace_path=output, geometry_trace_detail="none", defer_correspondence=defer)
        self.frames = iter(frames for frames, _ in queries)
        self.calls = 0
        self.set_env(object(), camera_height=256, camera_width=256)

    def _capture_current_frames(self):
        return next(self.frames)

    def _compute_correspondence(self, *args):
        self.calls += 1
        return super()._compute_correspondence(*args)


def replay(queries, output, *, defer):
    tracer = ReplayTracer(queries, output, defer=defer)
    policy = WristRiskPolicy()
    decisions = []
    for frames, selections in queries:
        tracer.before_get_action()
        if tracer._previous_frames is not frames:
            raise ValueError("Fresh frame was not retained")
        for stream, selection in selections.items():
            tracer.on_selection(selection)
            tokens = tracer.risk_aware_kv_transport_target_filtered_token_ids(selection, policy)
            decisions.append((tokens, tracer._pending_wrist_risk_decisions.get(stream)))
        decisions.append(tracer.drain_pending_kv_moves())
        tracer.after_get_action()
    return decisions, tracer.calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(ROOT / "runs"):
        parser.error("Output must be under project runs")
    queries = load_queries()
    rows = {}
    for label, streams in (
        ("recorded", STREAMS), ("primary_only", ("primary",)), ("without_selection", ())
    ):
        case = [(frames, {s: v for s, v in selections.items() if s in streams})
                for frames, selections in queries]
        path = output.with_suffix(".unused")
        eager_decisions, eager_calls = replay(case, path, defer=False)
        deferred_decisions, deferred_calls = replay(case, path, defer=True)
        if eager_decisions != deferred_decisions:
            raise ValueError(f"Different masks, risk decisions, or moves for {label}")
        samples = [[], []]
        for block in range(33):
            for flag in ((0, 1) if block % 2 == 0 else (1, 0)):
                start = perf_counter_ns()
                replay(case, path, defer=bool(flag))
                if block >= 12:
                    samples[flag].append((perf_counter_ns() - start) / len(case) / 1e6)
        rows[label] = {
            "queries": len(case), "selections": sum(len(s) for _, s in case),
            "eager_calls": eager_calls, "deferred_calls": deferred_calls,
            "eager_ms_per_query": samples[0], "deferred_ms_per_query": samples[1],
            "median_paired_delta_ms_per_query": median(
                new - old for old, new in zip(*samples, strict=True)
            ),
        }
    payload = {
        "scope": "CPU component replay on hashes checked saved geometry. Capture/model excluded.",
        "source_run": str(RUN.relative_to(ROOT)),
        "tracer_sha256": hashlib.sha256(Path(rollout.__file__).read_bytes()).hexdigest(),
        "rows": rows,
    }
    with output.open("x") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
