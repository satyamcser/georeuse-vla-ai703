"""Measure copy scaling on the local 2080 Ti and relate it to recorded demand."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import torch

from analysis import kv_batched_copy_probe as kv
from analysis.georeuse_local_2080_smoke import ROOT, local_gpu

SHAPE = (1, 32, 605, 128)
START = 2
BLOCKS, PAIRS_PER_BLOCK, WARMUP_PAIRS = 8, 8, 8
SEED = 703
BASELINE = ROOT / "analysis/stage1_paired_cache_epoch_production_20261003_report.json"
PROFILE = ROOT / "analysis/stage1_paired_overhead_breakdown_20261003.json"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def historical_demand():
    profile = json.loads(PROFILE.read_bytes())
    profile_root = ROOT / profile["run_root"]
    pins = profile["source_artifact_sha256"]
    counts = Counter()
    per_case = {}
    for case, expected in sorted(profile["warmed_records_by_case"].items()):
        paths = [profile_root / case / name for name in ("query_timing.jsonl", "vla_cache_geometry_timing_trace.jsonl")]
        for path in paths:
            if hashlib.sha256(path.read_bytes()).hexdigest() != pins[str(path.relative_to(ROOT))]:
                raise ValueError(f"Changed historical profile input: {path}")
        timing, geometry = (read_rows(path) for path in paths)
        case_counts = Counter()
        for query, row in zip(timing, geometry, strict=True):
            if query["task_query_index"] != row["query_index"]:
                raise ValueError("Historical timing records disagree on query identity")
            if not query["excluded_warmup"]:
                case_counts[row["counts"].get("kv_move_staging_moves", 0)] += 1
        if case_counts.total() != expected:
            raise ValueError("Historical timing denominator changed")
        counts.update(case_counts)
        per_case[case] = dict(sorted(case_counts.items()))
    if counts.total() != 258 or counts.total() - counts[0] != profile["queries_with_staged_moves"]:
        raise ValueError("Historical staged move tally differs")
    return dict(sorted(counts.items())), per_case


def point_summary(samples):
    flat = [value for block in samples for value in block]
    return {"median_ms": statistics.median(flat),
            "p95_ms": sorted(flat)[math.ceil(0.95 * len(flat)) - 1], "blocks_ms": samples}


def paired_summary(reference, candidate, seed):
    deltas = [[new - old for old, new in zip(a, b, strict=True)] for a, b in zip(reference, candidate, strict=True)]
    centers = [statistics.median(block) for block in deltas]
    rng = random.Random(seed)
    resamples = sorted(statistics.median(rng.choices(centers, k=len(centers))) for _ in range(2000))
    return {"reference": point_summary(reference), "candidate": point_summary(candidate),
            "candidate_minus_reference_ms": point_summary(deltas), "block_median_deltas_ms": centers,
            "descriptive_block_bootstrap_95_ms": [resamples[49], resamples[1949]],
            "candidate_faster_pairs": sum(delta < 0 for block in deltas for delta in block)}


def verify_exact(reference, candidate, word):
    for left, right in zip((*reference[0], *reference[1]), (*candidate[0], *candidate[1]), strict=True):
        if not torch.equal(left.view(word), right.view(word)):
            raise ValueError("Cache bytes differ")


def bench(layers, count, dtype, strided, seed):
    word = torch.int16 if dtype == torch.bfloat16 else torch.int32
    # Use a cycle for multi-move cells and one distinct source/target otherwise.
    moves = ((257, 258),) if count == 1 else tuple(
        (257 + index, 257 + (index + 1) % count) for index in range(count)
    )
    torch.manual_seed(seed)
    reference = kv.make_cache(SHAPE, START + layers, dtype, strided)
    candidate = tuple([tensor.clone(memory_format=torch.preserve_format) for tensor in group] for group in reference)
    untouched = tuple([tensor.clone(memory_format=torch.preserve_format) for tensor in group[:START]]
                      for group in reference)
    calls = ((kv.reference_copy, reference), (kv.batched_copy, candidate))
    for operation, cache in calls:
        operation(*cache, moves, START)
    verify_exact(reference, candidate, word)

    def trial(order):
        pair = [0.0, 0.0]
        for index in order:
            operation, cache = calls[index]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            operation(*cache, moves, START)
            torch.cuda.synchronize()
            pair[index] = (time.perf_counter_ns() - start) / 1e6
        return pair

    for i in range(WARMUP_PAIRS):
        trial((0, 1) if i % 2 == 0 else (1, 0))
    reference_times, candidate_times = [], []
    for block in range(BLOCKS):
        pairs = [trial((0, 1) if (i + block) % 2 == 0 else (1, 0)) for i in range(PAIRS_PER_BLOCK)]
        old, new = zip(*pairs, strict=True)
        reference_times.append(old)
        candidate_times.append(new)
    verify_exact(reference, candidate, word)
    verify_exact(untouched, tuple(group[:START] for group in candidate), word)
    return {"copied_layers": layers, "moves": count, "dtype": str(dtype),
            "layout": "token-major" if strided else "contiguous", "exact_before_and_after_timing": True,
            **paired_summary(reference_times, candidate_times, seed)}


def budget(counts, rows):
    baseline = json.loads(BASELINE.read_bytes())
    gap = baseline["matched_mean_delta_ms"]
    demand = sum(counts.values()) - counts[0]
    per_query = sum(
        -row["candidate_minus_reference_ms"]["median_ms"] * counts[row["moves"]] / sum(counts.values())
        for row in rows if row["copied_layers"] == 30 and row["dtype"] == str(torch.bfloat16)
        and row["layout"] == "contiguous" and row["moves"] in counts and row["moves"]
    )
    return {"historical_mean_gap_ms_per_query": gap, "profile_stage_move_queries": demand,
            "profile_warmed_queries": sum(counts.values()), "profile_move_counts": counts,
            "required_saving_ms_per_positive_query": gap / (demand / sum(counts.values())),
            "local_median_weighted_saving_scenario_ms_per_query": per_query,
            "scope": "Cross-run scenario using staged move demand and local component medians; no policy prediction"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / "runs"):
        parser.error("Output must be in the project runs directory")
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    report = {"scope": "Shared-workstation GPU engineering component test without model inference",
              "pid": os.getpid(), "shape": SHAPE, "start_layer": START, "blocks": BLOCKS,
              "pairs_per_block": PAIRS_PER_BLOCK, "warmup_pairs": WARMUP_PAIRS,
              "torch": torch.__version__, "triton": kv.triton.__version__, "seed": SEED, "rows": []}
    print(f"runner_pid={os.getpid()}", flush=True)
    with args.output.open("x") as handle:
        try:
            counts, per_case = historical_demand()
            report["profile_counts_by_case"] = per_case
            report["before"] = local_gpu(uuid)
            torch.cuda.set_per_process_memory_fraction(0.19)
            torch.cuda.reset_peak_memory_stats()
            if torch.cuda.get_device_capability() != (7, 5):
                raise ValueError("Expected the local Turing device")
            at_depth = [(layers, moves, torch.bfloat16, False) for layers in (1, 4, 8, 16)
                        for moves in (1, 27, 128)]
            at_full = [(30, moves, torch.bfloat16, False) for moves in sorted({1, 8, 27, 48, 128, *counts} - {0})]
            layouts = [(30, moves, dtype, transpose) for moves in (27, 128)
                       for dtype, transpose in ((torch.bfloat16, True), (torch.float32, False), (torch.float32, True))]
            matrix = at_depth + at_full + layouts
            random.Random(SEED).shuffle(matrix)
            for i, cell in enumerate(matrix):
                local_gpu(uuid)
                row = bench(*cell, SEED + i)
                report["rows"].append(row)
                print(f"{i + 1}/{len(matrix)} exact: {row['copied_layers']} layers, {row['moves']} moves, "
                      f"{row['dtype']}, {row['layout']}", flush=True)
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            report["budget"] = budget(counts, report["rows"])
            report["after"] = local_gpu(uuid)
            report["status"] = "complete"
        except Exception as error:
            report.update(status="failed", error=repr(error))
            raise
        finally:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
