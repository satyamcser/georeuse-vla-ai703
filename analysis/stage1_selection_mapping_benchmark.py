"""Paired CPU benchmark of immutable selection field reads versus recursive copying."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from georeuse.experiments.vla_cache_attention_probe import summarize_task_relevant_selection
from georeuse.experiments.vla_cache_rollout_geometry import _as_mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for candidate_count in (32, 128, 256):
        summary = summarize_task_relevant_selection(
            stream="wrist", static_patch_ids=range(candidate_count),
            top_attention_patch_ids=range(0, candidate_count, 7), token_offset=257,
        )
        assert _as_mapping(summary) == asdict(summary)
        functions = {"recursive_asdict": asdict, "immutable_field_reads": _as_mapping}
        samples = {name: [] for name in functions}
        for function in functions.values():
            for _ in range(100):
                function(summary)
        for repeat in range(21):
            order = list(functions)
            if repeat % 2:
                order.reverse()
            for name in order:
                started = time.perf_counter_ns()
                for _ in range(250):
                    functions[name](summary)
                samples[name].append((time.perf_counter_ns() - started) / 250 / 1000)
        rows.append({
            "static_patch_count": candidate_count, "samples_us": samples,
            "median_us": {name: statistics.median(values) for name, values in samples.items()},
            "median_paired_delta_us": statistics.median([
                new - old for new, old in zip(samples["immutable_field_reads"],
                                              samples["recursive_asdict"], strict=True)
            ]),
        })
    source = Path("georeuse/experiments/vla_cache_rollout_geometry.py")
    payload = {
        "benchmark": "selection_mapping_cpu", "python": platform.python_version(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "rows": rows,
        "limitation": "Synthetic CPU field conversion only; not rollout or GPU speedup evidence.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{key: value for key, value in row.items() if key != "samples_us"}
                      for row in rows], indent=2))


if __name__ == "__main__":
    main()
