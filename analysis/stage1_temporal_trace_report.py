"""Validate real temporal diagnostic records, without claiming production latency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.stage1_correspondence_optimized_profile_report import load_jsonl, parse_stdout
from analysis.stage1_paired_profile_report import validate_queries


def summarize_rows(rows):
    if not rows:
        raise ValueError("Empty temporal trace")
    counts = {name: 0 for name in (
        "queries", "cached_queries", "cached_camera_samples", "current_as_previous_samples",
        "previous_differs_from_cache_epoch_samples", "static_same_image_samples",
        "model_tensor_changed_from_previous_query",
    )}
    previous = None
    for row in rows:
        if not row["succeeded"] or not row["returned_cache"]:
            raise ValueError("Diagnostic contains failed query or absent returned cache")
        if len(row["prepared_calls"]) != 2 or any(
            len(images) != 2 for images in row["prepared_calls"]
        ):
            raise ValueError("Expected current and previous two-camera preprocessing calls")
        if not row.get("model_pixel_tensor"):
            raise ValueError("Actual model pixel tensor was not captured")
        counts["queries"] += 1
        if not row["has_cache"]:
            if row["query_index"] != 0 or row["static_calls"]:
                raise ValueError("Initial query has unexpected epoch or static calls")
            previous = row
            continue
        if previous is None or previous["episode_index"] != row["episode_index"]:
            raise ValueError("Cached query lacks a preceding query in its episode")
        if row["query_index"] != previous["query_index"] + 1:
            raise ValueError("Query epoch ordering is broken")
        if not row["cache_identity_matches"] or (
            row["cache_epoch_images"] != previous["current_images"]
            or row["cache_epoch_prepared_images"] != previous["prepared_calls"][0]
            or row["cache_epoch_pixel_tensor"] != previous["model_pixel_tensor"]
        ):
            raise ValueError("Recorded cache provenance does not match previous query")
        if len(row["static_calls"]) != 2:
            raise ValueError("Expected two actual static-detector calls")
        counts["cached_queries"] += 1
        counts["model_tensor_changed_from_previous_query"] += (
            row["model_pixel_tensor"] != row["cache_epoch_pixel_tensor"]
        )
        for stream, call in enumerate(row["static_calls"]):
            if (call["current"] != row["prepared_calls"][0][stream]
                    or call["previous"] != row["prepared_calls"][1][stream]):
                raise ValueError("Static detector inputs do not match recorded preprocessing")
            counts["cached_camera_samples"] += 1
            counts["current_as_previous_samples"] += call["current"] == call["previous"]
            counts["static_same_image_samples"] += call["identical"]
            counts["previous_differs_from_cache_epoch_samples"] += (
                call["previous"] != row["cache_epoch_prepared_images"][stream]
            )
        previous = row
    return counts


def build_report(root, *, allow_partial=False):
    exit_code = int((root / "exit_code.txt").read_text().strip())
    if exit_code != 0 and not allow_partial:
        raise ValueError("Diagnostic has not completed successfully")
    protocol = (root / "temporal_protocol.txt").read_text().strip()
    if protocol not in ("faithful-upstream", "cache-epoch"):
        raise ValueError("Unknown temporal protocol")
    cases, deferred = [], []
    for index, label in enumerate(("official", "georeuse")):
        case = root / f"case-{index:02d}-{label}-seed-7"
        required = ("query_timing.manifest.json", "query_timing.jsonl",
                    "temporal_frames.jsonl", "stdout.log")
        if allow_partial and not all((case / name).exists() for name in required):
            deferred.append({"label": label, "reason": "No complete case artifact set"})
            continue
        manifest = json.loads((case / "query_timing.manifest.json").read_text())
        if (manifest["temporal_frame_protocol"] != protocol
                or not manifest["temporal_frame_trace"] or manifest["label"] != label):
            raise ValueError("Case diagnostic manifest mismatch")
        timing = load_jsonl(case / "query_timing.jsonl")
        validate_queries(timing)
        rows = load_jsonl(case / "temporal_frames.jsonl")
        if len(rows) != len(timing) or any(
            row["query_index"] != query["task_query_index"]
            for row, query in zip(rows, timing, strict=True)
        ):
            raise ValueError("Timing and temporal query records are not aligned")
        episodes = parse_stdout(case)
        cases.append({"label": label, "case": case.name, "counts": summarize_rows(rows),
                      "episodes": episodes, "successes": sum(row["success"] for row in episodes)})
    return {
        "root": str(root), "protocol": protocol, "cases": cases,
        "exit_code": exit_code, "complete": exit_code == 0 and not deferred,
        "deferred_cases": deferred,
        "limitation": "Instrumented single-seed diagnostic, not production latency or independent "
                      "quality evidence. Cache epoch means the prior query producing returned "
                      "cache, "
                      "not an assertion that every reused KV slot was freshly computed then.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    report = build_report(args.run_root, allow_partial=args.allow_partial)
    lines = ["# Real Temporal Frame Diagnostic", "", f"Protocol: `{report['protocol']}`.",
             "", report["limitation"], ""]
    for case in report["cases"]:
        lines.extend([f"## {case['label'].title()}", "",
                      f"Subset successes: {case['successes']}/4.", "",
                      *[f"- {name}: {value}" for name, value in case["counts"].items()], ""])
    lines.extend([f"Batch complete: {report['complete']}; exit code: {report['exit_code']}.",
                  f"Deferred conditions: {report['deferred_cases']}.", ""])
    args.output_stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    args.output_stem.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
