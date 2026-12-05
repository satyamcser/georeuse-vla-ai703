"""Align recorded geometry timing with the paired profile's warmed-query boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analysis.stage1_mixed_profile_timing_report import load_jsonl, summarize_timing
from analysis.stage1_paired_profile_report import build_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    paired = build_payload(args.run_root)
    warmed = []
    source_hashes = {}
    case_counts = {}
    for case in sorted(args.run_root.glob("case-*-georeuse-seed-*")):
        timing_path = case / "vla_cache_geometry_timing_trace.jsonl"
        query_path = case / "query_timing.jsonl"
        geometry = load_jsonl(timing_path)
        queries = load_jsonl(query_path)
        if not geometry or len(geometry) != len(queries):
            raise ValueError(f"Missing or unaligned geometry/query records in {case}")
        selected = []
        for geometry_row, query in zip(geometry, queries, strict=True):
            if geometry_row["query_index"] != query["task_query_index"]:
                raise ValueError(f"Task-query index mismatch in {case}")
            if not query["excluded_warmup"]:
                selected.append(geometry_row)
        case_counts[case.name] = len(selected)
        warmed.extend(selected)
        source_hashes[str(timing_path)] = hashlib.sha256(timing_path.read_bytes()).hexdigest()
        source_hashes[str(query_path)] = hashlib.sha256(query_path.read_bytes()).hexdigest()
    if not warmed:
        raise ValueError("No warmed geometry timing records")
    payload = {
        "run_root": str(args.run_root), "warmed_records_by_case": case_counts,
        "source_artifact_sha256": source_hashes, "timing": summarize_timing(warmed),
        "queries_with_staged_moves": sum(
            row.get("counts", {}).get("kv_move_staging_moves", 0) > 0 for row in warmed
        ),
        "paired_report": paired,
        "limitations": [
            "Instrumented run; component timings do not directly measure production mode.",
            "Buckets overlap; before_get_action includes capture and correspondence.",
            "Model-action timing contains geometry joins, risk gates, staging and KV application.",
            "KV application has no separate timing bucket; staging is not application cost.",
            "Components cannot be summed into a complete causal explanation of paired overhead.",
        ],
    }
    buckets = payload["timing"]["timing"]
    lines = [
        "# Paired Runtime Overhead Diagnosis", "",
        f"Source: `{args.run_root.name}`. {len(warmed)} aligned warmed GeoReuse queries.", "",
        "| Recorded bucket | Mean ms/query |", "|---|---:|",
        *[f"| {key} | {buckets[key]['mean_all_ms']:.4f} |" for key in (
            "before_get_action_ms", "capture_frames_ms", "correspondence_ms",
            "correspondence_summary_ms", "geometry_join_ms", "kv_move_staging_ms",
            "wrist_risk_decision_ms", "after_get_action_ms",
        ) if key in buckets], "",
        f"Queries with staged moves: {payload['queries_with_staged_moves']}/{len(warmed)}.", "",
        "Next candidate: `_capture_calibrated_frames` force-refreshes observations even though",
        "the upstream episode loop already holds the observation used to prepare policy inputs.",
        "Verify raw RGB/depth freshness and numerical equivalence in the pinned simulator",
        "before passing that observation into geometry capture. Keep current runtime fixed",
        "until its active paired profile exits.", "",
        *payload["limitations"], "",
    ]
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    args.output_stem.with_suffix(".json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    args.output_stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
