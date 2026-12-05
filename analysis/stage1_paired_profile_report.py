#!/usr/bin/env python3
"""Validate and summarize a complete same-GPU official/GeoReuse timing batch."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.stage1_correspondence_optimized_profile_report import (  # noqa: E402
    load_jsonl,
    parse_stdout,
)

TASKS = (0, 1, 2, 9)
SEEDS = (7, 11, 13)


def expected_cases() -> list[tuple[str, str, int]]:
    cases = []
    for seed in SEEDS:
        labels = ("georeuse", "official", "official", "georeuse") if seed == 11 else (
            "official", "georeuse", "georeuse", "official"
        )
        for label in labels:
            cases.append((f"case-{len(cases):02d}-{label}-seed-{seed}", label, seed))
    return cases


def validate_queries(rows: list[dict]) -> dict[int, list[dict]]:
    if not rows:
        raise ValueError("No query timing records")
    by_task = {task: [] for task in TASKS}
    for index, row in enumerate(rows):
        task = row["task_id"]
        if task not in by_task:
            raise ValueError("Unexpected task in query trace")
        task_index = len(by_task[task])
        if row["process_query_index"] != index or row["task_query_index"] != task_index:
            raise ValueError("Query indices are missing, repeated, or out of order")
        expected_warmup = index < 3 or task_index < 2
        if type(row["excluded_warmup"]) is not bool or row["excluded_warmup"] != expected_warmup:
            raise ValueError("Warmup labels differ from the predefined protocol")
        elapsed = float(row["elapsed_ms"])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid query latency")
        by_task[task].append(row)
    order = list(dict.fromkeys(row["task_id"] for row in rows))
    if order != list(TASKS):
        raise ValueError("Task order differs from the protocol")
    ranks = [TASKS.index(row["task_id"]) for row in rows]
    if ranks != sorted(ranks):
        raise ValueError("Queries from different tasks are interleaved")
    for task_rows in by_task.values():
        if not any(not row["excluded_warmup"] for row in task_rows):
            raise ValueError("A task has no measured queries after warmup")
    return by_task


def timing_stats(rows: list[dict]) -> dict:
    values = [float(row["elapsed_ms"]) for row in rows]
    return {
        "queries": len(values), "mean_ms": mean(values), "median_ms": median(values),
        "p95_ms": float(np.quantile(values, 0.95)),
    }


def build_payload(root: Path) -> dict:
    if (root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("Batch is incomplete or did not exit successfully")
    profile_trace_mode = (
        (root / "profile_trace_mode.txt").read_text().strip()
        if (root / "profile_trace_mode.txt").exists()
        else "instrumented"
    )
    cases = expected_cases()
    found = {path.name for path in root.glob("case-*") if path.is_dir()}
    if found != {name for name, _, _ in cases}:
        raise ValueError("Expected all twelve planned case directories")
    gpu_index = (root / "gpu.txt").read_text().strip()
    cells = {}
    queries_by_label = {label: [] for label in ("official", "georeuse")}
    outcomes_by_label = {label: [] for label in queries_by_label}
    case_rows = []
    source_hashes, gpu_uuids, temporal_protocols = set(), set(), set()
    for case_name, label, seed in cases:
        case_dir = root / case_name
        manifest = json.loads((case_dir / "query_timing.manifest.json").read_text())
        if (manifest["label"], manifest["seed"], manifest["tasks"]) != (
            label, seed, list(TASKS)
        ):
            raise ValueError("Case manifest does not match the planned condition")
        if manifest["cuda_visible_devices"] != gpu_index:
            raise ValueError("Visible GPU changed between cases")
        expected_mode = "off" if label == "official" else (
            "kv-transport-inline-filter-dynamic-wrist-risk"
        )
        if manifest["mode"] != expected_mode:
            raise ValueError("Case uses an unexpected cache mode")
        protocol = manifest.get("temporal_frame_protocol", "faithful-upstream")
        if protocol not in ("faithful-upstream", "cache-epoch"):
            raise ValueError("Unknown temporal protocol")
        temporal_protocols.add(protocol)
        if manifest.get("temporal_frame_trace") is not None:
            raise ValueError("Temporal diagnostic is not a production paired latency profile")
        if manifest.get("decoder_boundary_trace") is not None:
            raise ValueError("Decoder diagnostic is not a production paired latency profile")
        if (manifest.get("cache_slot_trace") is not None
                or manifest.get("vision_boundary_trace") is not None):
            raise ValueError("Cache-slot diagnostic is not a production paired latency profile")
        if manifest.get("frame_coherence_trace") is not None:
            raise ValueError(
                "Frame coherence diagnostic is not a production paired latency profile"
            )
        if manifest.get("sensor_origin_trace") is not None:
            raise ValueError("Sensor-origin diagnostic is not a production paired latency profile")
        source_hashes.add(manifest["transport_source_sha256"])
        with (case_dir / "gpu_before.csv").open() as handle:
            gpu_rows = list(csv.reader(handle, skipinitialspace=True))
        selected = [row for row in gpu_rows if row[0] == gpu_index]
        if len(selected) != 1:
            raise ValueError("Selected GPU missing from occupancy snapshot")
        gpu_uuids.add(selected[0][1])
        queries = load_jsonl(case_dir / "query_timing.jsonl")
        by_task = validate_queries(queries)
        episodes = parse_stdout(case_dir)
        if {row["seed"] for row in episodes} != {seed}:
            raise ValueError("Episode seed differs from the case manifest")
        outcomes_by_label[label].extend(episodes)
        queries_by_label[label].extend(queries)
        for task, task_rows in by_task.items():
            warmed = [row for row in task_rows if not row["excluded_warmup"]]
            cells.setdefault((seed, task, label), []).append(timing_stats(warmed)["mean_ms"])
        case_rows.append({
            "case": case_name, "label": label, "seed": seed,
            "successes": sum(row["success"] for row in episodes),
            "all_queries": timing_stats(queries),
            "warmed_queries": timing_stats([r for r in queries if not r["excluded_warmup"]]),
        })
    if len(source_hashes) != 1 or len(gpu_uuids) != 1:
        raise ValueError("Transport implementation or physical GPU changed during the batch")
    if len(temporal_protocols) != 1:
        raise ValueError("Temporal protocol changed during the batch")
    pairs = []
    for seed in SEEDS:
        for task in TASKS:
            official = cells[(seed, task, "official")]
            georeuse = cells[(seed, task, "georeuse")]
            if len(official) != 2 or len(georeuse) != 2:
                raise ValueError("Expected two repeats per task/seed/condition")
            old, new = mean(official), mean(georeuse)
            pairs.append({
                "seed": seed, "task": task, "official_ms": old, "georeuse_ms": new,
                "delta_ms": new - old, "delta_pct": 100 * (new - old) / old,
            })
    aggregate = {}
    for label, rows in queries_by_label.items():
        episodes = outcomes_by_label[label]
        aggregate[label] = {
            "successes": sum(row["success"] for row in episodes), "episodes": len(episodes),
            "all_query_timing": timing_stats(rows),
            "warmed_query_timing": timing_stats([r for r in rows if not r["excluded_warmup"]]),
            "matched_episode_mean_ms": mean(pair[f"{label}_ms"] for pair in pairs),
            "reported_mean_step_ms": mean(row["average_step_ms"] for row in episodes),
        }
    seed_deltas = [
        mean(row["delta_ms"] for row in pairs if row["seed"] == seed) for seed in SEEDS
    ]
    bootstrap = np.mean(
        np.random.default_rng(703).choice(seed_deltas, size=(5000, len(SEEDS))), axis=1
    )
    limitations = [
        "Repeated deterministic trials are timing repeats, not independent quality samples.",
        "Only three seed blocks; bootstrap intervals are descriptive, "
        "not a final significance claim.",
        "Pre-case occupancy snapshots cannot guarantee GPU exclusivity during each case.",
        "Query timing measures full get_action action-chunk latency, "
        "not individual control steps.",
    ]
    if profile_trace_mode == "production":
        limitations.append(
            "GeoReuse diagnostic geometry timing and KV summary trace writes were disabled."
        )
    else:
        limitations.append(
            "GeoReuse diagnostic geometry/KV summaries remain enabled; "
            "this is an instrumented profile."
        )
    return {
        "root": str(root), "complete": True,
        "host": (root / "host.txt").read_text().strip(),
        "physical_gpu": gpu_index, "gpu_uuid": next(iter(gpu_uuids)),
        "profile_trace_mode": profile_trace_mode,
        "temporal_frame_protocol": next(iter(temporal_protocols)),
        "transport_source_sha256": next(iter(source_hashes)),
        "aggregate": aggregate, "cases": case_rows, "matched_task_seed_pairs": pairs,
        "matched_mean_delta_ms": mean(seed_deltas),
        "seed_cluster_bootstrap_95pct_ms": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "limitations": limitations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    payload = build_payload(args.run_root)
    aggregate = payload["aggregate"]
    lines = [
        "# Same-GPU Paired Profile", "",
        f"Host `{payload['host']}`; physical GPU `{payload['physical_gpu']}`; "
        "12 invocations / 48 episodes. All planned case identities and query records validated.",
        f"Trace mode: `{payload['profile_trace_mode']}`.",
        f"Temporal protocol: `{payload['temporal_frame_protocol']}`.",
        "", "| Metric | Official VLA-Cache | GeoReuse |", "|---|---:|---:|",
    ]
    left, right = aggregate["official"], aggregate["georeuse"]
    lines.append(f"| Success | {left['successes']}/24 | {right['successes']}/24 |")
    lines.append(
        f"| Matched episode mean warmed query ms | {left['matched_episode_mean_ms']:.2f} | "
        f"{right['matched_episode_mean_ms']:.2f} |"
    )
    for key in ("all_query_timing", "warmed_query_timing"):
        for metric in ("queries", "mean_ms", "median_ms", "p95_ms"):
            lines.append(
                f"| {key}: {metric} | {left[key][metric]:.2f} | {right[key][metric]:.2f} |"
            )
    lines.extend([
        "", "Matched GeoReuse minus official query delta: "
        f"{payload['matched_mean_delta_ms']:+.2f} ms.",
        "", "| Seed | Task | Official query ms | GeoReuse query ms | Delta |",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in payload["matched_task_seed_pairs"]:
        lines.append(
            f"| {row['seed']} | {row['task']} | {row['official_ms']:.2f} | "
            f"{row['georeuse_ms']:.2f} | {row['delta_ms']:+.2f} ms ({row['delta_pct']:+.1f}%) |"
        )
    lines.extend(["", *payload["limitations"], ""])
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    args.output_stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    args.output_stem.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps(aggregate, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
