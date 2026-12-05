"""Isolated single-pass filter/staging candidate; active runtime is unchanged."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from analysis.stage1_geometry_finite_benchmark import make_correspondence
from georeuse.cache import CacheTokenMove
from georeuse.experiments.libero_correspondence import summarize_token_correspondence
from georeuse.experiments.vla_cache_attention_probe import summarize_task_relevant_selection
from georeuse.experiments.vla_cache_rollout_geometry import (
    SameFrameGeometryTracer,
    _as_mapping,
    _elapsed_ms,
    _rotate_patch_id_180,
)
from georeuse.policy import WristRiskConfig, WristRiskPolicy
from georeuse.transport import TransportAction


class SinglePassTracer(SameFrameGeometryTracer):
    def kv_transport_target_filtered_token_ids(self, selection_summary):
        started = time.perf_counter()
        summary = _as_mapping(selection_summary)
        join = self._geometry_join(selection_summary)
        if join is None:
            return None
        offset = int(summary["token_offset"])
        attention = {int(value) for value in summary.get("top_attention_patch_ids", ())}
        tokens, moves = [], []
        for decision in join.plan.decisions:
            if not decision.reusable or decision.target_token_index is None:
                continue
            target = _rotate_patch_id_180(
                decision.target_token_index, rows=self.token_grid_rows, cols=self.token_grid_cols,
            )
            if target in attention:
                continue
            tokens.append(target + offset)
            if decision.action is TransportAction.TRANSPORT:
                source = _rotate_patch_id_180(
                    decision.source_token_index,
                    rows=self.token_grid_rows, cols=self.token_grid_cols,
                )
                moves.append(CacheTokenMove(source + offset, target + offset))
        self._pending_kv_moves.extend(moves)
        self._add_timing("kv_move_staging_ms", _elapsed_ms(started))
        self._increment_timing("kv_move_staging_calls", 1)
        self._increment_timing("kv_move_staging_moves", len(moves))
        return sorted(dict.fromkeys(tokens))


def tracer_for(cls, directory, stream, correspondence):
    tracer = cls(trace_path=directory / "unused.jsonl", geometry_trace_detail="none")
    tracer._current_correspondences[stream] = correspondence
    tracer._current_correspondence_summaries[stream] = summarize_token_correspondence(
        correspondence
    )
    return tracer


def verify(directory):
    configurations = 0
    for stream in ("primary", "wrist"):
        for kind in ("same", "moved", "mixed", "nonfinite"):
            correspondence = make_correspondence(kind)
            for count in (0, 32, 128, 256):
                for attention in ((), (0, 3, 7), tuple(range(256))):
                    summary = summarize_task_relevant_selection(
                        stream=stream, static_patch_ids=range(count),
                        top_attention_patch_ids=attention,
                        token_offset=1 if stream == "primary" else 257,
                        patch_count=256,
                    )
                    for limit in (0.0, 0.5, 1.0):
                        policy = WristRiskPolicy(WristRiskConfig(max_transport_rate=limit))
                        for selection in (summary, asdict(summary)):
                            outcomes = []
                            for cls in (SameFrameGeometryTracer, SinglePassTracer):
                                tracer = tracer_for(cls, directory, stream, correspondence)
                                tokens = tracer.risk_aware_kv_transport_target_filtered_token_ids(
                                    selection, policy,
                                )
                                outcomes.append((tokens, tracer.drain_pending_kv_moves(),
                                                 {name: asdict(decision) for name, decision in
                                                  tracer._pending_wrist_risk_decisions.items()},
                                                 tracer._current_geometry_joins))
                            if (outcomes[0][:2] != outcomes[1][:2]
                                    or outcomes[0][3] != outcomes[1][3]):
                                raise AssertionError((stream, kind, count, attention, limit))
                            # Nonfinite input produces NaN diagnostic metrics in both paths.
                            np.testing.assert_equal(outcomes[0][2], outcomes[1][2])
                            configurations += 1
    for cls in (SameFrameGeometryTracer, SinglePassTracer):
        tracer = cls(trace_path=directory / "unused.jsonl")
        if tracer.kv_transport_target_filtered_token_ids({"stream": "primary"}) is not None:
            raise AssertionError("Missing correspondence must return None")
        if tracer.drain_pending_kv_moves():
            raise AssertionError("Missing correspondence must not stage moves")
    return configurations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.parent
    checked = verify(directory)
    rows = []
    for count in (32, 128, 256):
        summary = summarize_task_relevant_selection(
            stream="wrist", static_patch_ids=range(count), top_attention_patch_ids=(0, 3, 7),
            token_offset=257, patch_count=256,
        )
        tracers = {
            "current_two_pass": tracer_for(
                SameFrameGeometryTracer, directory, "wrist", make_correspondence("mixed"),
            ),
            "candidate_single_pass": tracer_for(
                SinglePassTracer, directory, "wrist", make_correspondence("mixed"),
            ),
        }
        samples = {name: [] for name in tracers}
        for tracer in tracers.values():
            for _ in range(30):
                tracer.kv_transport_target_filtered_token_ids(summary)
                tracer.drain_pending_kv_moves()
        for block in range(21):
            order = tuple(tracers) if block % 2 == 0 else tuple(reversed(tracers))
            for name in order:
                tracer = tracers[name]
                started = time.perf_counter_ns()
                for _ in range(100):
                    tracer.kv_transport_target_filtered_token_ids(summary)
                    tracer.drain_pending_kv_moves()
                samples[name].append((time.perf_counter_ns() - started) / 100 / 1000)
        rows.append({"candidate_count": count, "samples_us": samples,
                     "median_us": {name: statistics.median(values)
                                   for name, values in samples.items()}})
    payload = {
        "equivalence_configurations": checked, "python": platform.python_version(),
        "rows": rows,
        "runtime_sha256": hashlib.sha256(Path(
            "georeuse/experiments/vla_cache_rollout_geometry.py"
        ).read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitation": "Synthetic cached-plan filtering/staging only, not full rollout. "
                      "Candidate staging timing includes filtering too; timing bucket "
                      "meaning and reduced join-cache-hit count must be documented "
                      "before runtime integration. Risk wrapper is unchanged.",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"equivalence_configurations": checked, "rows": [
        {key: value for key, value in row.items() if key != "samples_us"} for row in rows
    ]}, indent=2))


if __name__ == "__main__":
    main()
