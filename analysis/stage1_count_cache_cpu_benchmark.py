#!/usr/bin/env python3
"""Paired CPU measurements of scanning counts and precomputed counts."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.count_cache_reference import scanning_builder  # noqa: E402
from georeuse.experiments import vla_cache_geometry_join as join_module  # noqa: E402
from georeuse.geometry import TokenCorrespondence  # noqa: E402
from georeuse.transport import geometric_plan  # noqa: E402


def fixture(size: int, kind: str) -> TokenCorrespondence:
    source = np.arange(size, dtype=np.int64)
    targets = source.copy()
    valid = np.ones(size, dtype=np.bool_)
    if kind != "static":
        targets[1::3] = (targets[1::3] + 1) % max(size, 1)
        valid[2::5] = False
        targets[~valid] = -1
    if kind == "collisions" and size >= 4:
        targets[:4] = 0
        valid[:4] = True
    pixels = np.column_stack((source.astype(float), np.ones(size)))
    world = np.column_stack((source.astype(float), np.zeros(size), np.ones(size)))
    return TokenCorrespondence(source, targets, pixels, pixels.copy(), world, valid)


def summary_values(plan) -> tuple:
    return (
        plan.same_token_reuse_count, plan.transported_token_count, plan.recompute_count,
        plan.collision_recompute_count, plan.reuse_rate, plan.transport_rate,
        plan.recompute_rate,
    )


def sample(function, loops: int) -> float:
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        started = time.perf_counter_ns()
        for _ in range(loops):
            function()
        return (time.perf_counter_ns() - started) / loops / 1000.0
    finally:
        if was_enabled:
            gc.enable()


def paired_measure(functions: dict, loops: int, repetitions: int) -> dict:
    samples = {variant: [] for variant in functions}
    for function in functions.values():
        for _ in range(20):
            function()
    for repetition in range(repetitions):
        order = ("scan", "cached") if repetition % 2 == 0 else ("cached", "scan")
        for variant in order:
            samples[variant].append(sample(functions[variant], loops))
    deltas = np.asarray(samples["cached"]) - np.asarray(samples["scan"])
    rng = np.random.default_rng(703)
    bootstrap = np.median(rng.choice(deltas, size=(5000, repetitions)), axis=1)
    return {
        "loops_per_sample": loops, "paired_repetitions": repetitions,
        "samples_us": samples,
        "median_scan_us": median(samples["scan"]),
        "median_cached_us": median(samples["cached"]),
        "median_paired_delta_us": float(np.median(deltas)),
        "paired_delta_bootstrap_95pct_us": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=21)
    parser.add_argument("--join-loops", type=int, default=32)
    parser.add_argument("--read-loops", type=int, default=512)
    parser.add_argument("--pin-cpu", action="store_true")
    args = parser.parse_args()
    if min(args.repetitions, args.join_loops, args.read_loops) <= 0:
        parser.error("Benchmark counts must be positive")
    if args.pin_cpu and hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    scan_builder = scanning_builder()
    cached_builder = geometric_plan.build_georeuse_transport_plan
    results = []
    cases = [(0, "static"), (64, "mixed"), (128, "mixed"), (256, "mixed"),
             (128, "static"), (128, "collisions")]
    for size, kind in cases:
        correspondence = fixture(size, kind)
        candidates = tuple(range(size))
        plans = {
            "scan": scan_builder(correspondence, candidate_source_tokens=candidates),
            "cached": cached_builder(correspondence, candidate_source_tokens=candidates),
        }
        if plans["scan"].decisions != plans["cached"].decisions:
            raise AssertionError("Transport decisions differ")
        if summary_values(plans["scan"]) != summary_values(plans["cached"]):
            raise AssertionError("Summary values differ")
        reads = paired_measure(
            {key: lambda plan=plan: summary_values(plan) for key, plan in plans.items()},
            args.read_loops, args.repetitions,
        )

        def join(builder, candidates=candidates, correspondence=correspondence):
            original = join_module.build_georeuse_transport_plan
            join_module.build_georeuse_transport_plan = builder
            try:
                return join_module.join_post_attention_tokens_with_geometry(
                    stream="primary", remaining_token_ids=candidates, token_offset=0,
                    correspondence=correspondence,
                )
            finally:
                join_module.build_georeuse_transport_plan = original

        # Empty plans are checked above; the public join requires a nonempty source grid.
        joined = None
        if size:
            if asdict(join(scan_builder).summary) != asdict(join(cached_builder).summary):
                raise AssertionError("Production geometry-join summaries differ")
            joined = paired_measure(
                {"scan": lambda: join(scan_builder), "cached": lambda: join(cached_builder)},
                args.join_loops, args.repetitions,
            )
        results.append({
            "candidate_count": size, "kind": kind, "equivalent": True,
            "action_counts": summary_values(plans["cached"])[:4],
            "summary_reads": reads, "full_geometry_join": joined,
        })
    payload = {
        "date": "2026-10-02", "host": platform.node(), "python": sys.version,
        "numpy": np.__version__, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "clock_resolution_s": time.get_clock_info("perf_counter").resolution,
        "transport_source_sha256": hashlib.sha256(
            Path(geometric_plan.__file__).read_bytes()
        ).hexdigest(),
        "reference": "Semantic scanning ablation generated from production builder AST; "
        "not an archived historical revision.",
        "scope": "Synthetic CPU workload; full join includes construction/counting overhead. "
        "No GPU, simulator, neural model, or rollout performance is measured.",
        "results": results,
    }
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    args.output_stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Count-Cache CPU Benchmark", "", payload["reference"], "", payload["scope"], "",
        f"Host: `{payload['host']}`; CPU affinity: `{payload['cpu_affinity']}`; "
        f"paired repetitions: {args.repetitions}.", "",
        "| Candidates / case | Summary scan us | Summary cached us | Full join scan us | "
        "Full join cached us | Paired join delta us (95% interval) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in results:
        reads, joined = row["summary_reads"], row["full_geometry_join"]
        tail = "n/a | n/a | n/a"
        if joined:
            low, high = joined["paired_delta_bootstrap_95pct_us"]
            tail = (
                f"{joined['median_scan_us']:.2f} | {joined['median_cached_us']:.2f} | "
                f"{joined['median_paired_delta_us']:+.2f} [{low:+.2f}, {high:+.2f}]"
            )
        lines.append(
            f"| {row['candidate_count']} / {row['kind']} | {reads['median_scan_us']:.2f} | "
            f"{reads['median_cached_us']:.2f} | {tail} |"
        )
    lines.extend([
        "", "All cases produced identical decisions and summary values. Negative paired "
        "deltas favor cached counts. Intervals describe within-process repeated measurements "
        "and do not establish cross-machine or end-to-end speedup.", "",
    ])
    args.output_stem.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
