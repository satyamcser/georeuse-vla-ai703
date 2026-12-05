"""Isolate wrist-risk summary conversion costs without changing runtime code."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from analysis.stage1_geometry_finite_benchmark import make_correspondence
from georeuse.experiments.libero_correspondence import (
    TokenCorrespondenceSummary,
    summarize_token_correspondence,
)
from georeuse.experiments.vla_cache_geometry_join import (
    PostAttentionGeometryJoinSummary,
    join_post_attention_tokens_with_geometry,
)
from georeuse.policy import WristRiskConfig, WristRiskPolicy


def flat_summary_mapping(value):
    if isinstance(value, Mapping):
        return value
    # Exact types exclude subclasses that could introduce mutable/nested fields.
    if type(value) in (TokenCorrespondenceSummary, PostAttentionGeometryJoinSummary):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    return asdict(value)


def make_summaries(stream, kind, count):
    correspondence = make_correspondence(kind)
    offset = 1 if stream == "primary" else 257
    join = join_post_attention_tokens_with_geometry(
        stream=stream, remaining_token_ids=range(offset, offset + count),
        token_offset=offset, correspondence=correspondence,
    )
    return join.summary, summarize_token_correspondence(correspondence)


def evaluate(policy, stream, geometry, correspondence, converter):
    return policy.decide(
        stream=stream, geometry_summary=converter(geometry),
        correspondence_summary=converter(correspondence) if correspondence is not None else None,
    )


def verify():
    checked = 0
    for stream in ("primary", "wrist"):
        for kind in ("same", "moved", "mixed", "nonfinite"):
            for count in (0, 32, 128, 256):
                geometry, correspondence = make_summaries(stream, kind, count)
                np.testing.assert_equal(flat_summary_mapping(geometry), asdict(geometry))
                np.testing.assert_equal(
                    flat_summary_mapping(correspondence), asdict(correspondence),
                )
                for limit in (0.0, 0.2, 0.6, 1.0):
                    policy = WristRiskPolicy(WristRiskConfig(
                        max_reuse_rate=limit, max_transport_rate=limit, max_collision_rate=limit,
                        min_valid_correspondence_rate=limit,
                        max_mean_pixel_displacement_px=limit * 64,
                    ))
                    for supplied in (correspondence, None):
                        reference = evaluate(policy, stream, geometry, supplied, asdict)
                        candidate = evaluate(
                            policy, stream, geometry, supplied, flat_summary_mapping,
                        )
                        np.testing.assert_equal(asdict(reference), asdict(candidate))
                        checked += 1
    return checked


def benchmark(stream, count):
    geometry, correspondence = make_summaries(stream, "mixed", count)
    policy = WristRiskPolicy()
    functions = {
        "recursive_summary_copy": lambda: evaluate(
            policy, stream, geometry, correspondence, asdict,
        ),
        "flat_summary_fields": lambda: evaluate(
            policy, stream, geometry, correspondence, flat_summary_mapping,
        ),
    }
    samples = {name: [] for name in functions}
    for function in functions.values():
        for _ in range(50):
            function()
    for block in range(21):
        order = tuple(functions) if block % 2 == 0 else tuple(reversed(functions))
        for name in order:
            started = time.perf_counter_ns()
            for _ in range(250):
                functions[name]()
            samples[name].append((time.perf_counter_ns() - started) / 250 / 1000)
    reference, candidate = samples.values()
    return {
        "stream": stream, "candidate_count": count, "samples_us": samples,
        "median_us": {name: statistics.median(values) for name, values in samples.items()},
        "median_paired_delta_us": statistics.median(
            new - old for old, new in zip(reference, candidate, strict=True)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = verify()
    rows = [benchmark(stream, count) for stream in ("primary", "wrist")
            for count in (0, 32, 128, 256)]
    paths = [Path(__file__), Path("georeuse/experiments/vla_cache_rollout_geometry.py"),
             Path("georeuse/experiments/vla_cache_geometry_join.py"),
             Path("georeuse/experiments/libero_correspondence.py"),
             Path("georeuse/policy/wrist_risk.py")]
    payload = {
        "equivalence_configurations": checked, "python": platform.python_version(),
        "numpy": np.__version__, "rows": rows,
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in paths},
        "runtime_integrated": False,
        "limitation": "Synthetic summary conversion plus exact policy evaluation only; "
                      "cached joins, correspondence, rendering and GPU application excluded. "
                      "CPU differences are not full-query latency evidence.",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"equivalence_configurations": checked, "rows": [
        {key: value for key, value in row.items() if key != "samples_us"} for row in rows
    ]}, indent=2))


if __name__ == "__main__":
    main()
