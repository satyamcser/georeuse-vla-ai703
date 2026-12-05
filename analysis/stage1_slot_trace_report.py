"""Validate slot metadata and quantify computation age, not neural-state safety."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def summarize_rows(rows):
    rows = iter(rows)
    header = next(rows, {})
    if header.get("kind") != "header" or header.get("schema_version") != 1:
        raise ValueError("Missing supported trace header")
    if header.get("protocol") != "cache-epoch" or header.get("visual_start") != 1:
        raise ValueError("Unsupported temporal/visual contract")
    patches = header["patches_per_camera"]
    if type(patches) is not int or patches < 1:
        raise ValueError("Invalid patch count")
    references = {}
    previous = None
    counts, ages, unknowns, event_counts = Counter(), Counter(), Counter(), Counter()
    by_layer = {}
    for row in rows:
        if row.get("kind") != "query":
            raise ValueError("Unexpected trace row")
        episode, query = row["episode"], row["query"]
        if previous is None or episode != previous["episode"]:
            expected_episode = 0 if previous is None else previous["episode"] + 1
            if episode != expected_episode or query != 0 or row["has_cache"]:
                raise ValueError("Invalid episode/reset sequence")
            previous = None
        elif query != previous["query"] + 1:
            raise ValueError("Missing/duplicate model query")
        if len(row["current_images"]) != 2 or len(row["frame_references"]) != 2:
            raise ValueError("Two camera references required")
        for camera, reference in zip(("primary", "wrist"), row["frame_references"], strict=True):
            if (reference["episode"], reference["query"], reference["camera"]) != (
                episode, query, camera,
            ):
                raise ValueError("Frame reference epoch/camera mismatch")
            references[(episode, query, camera)] = reference
        if len(row["slots"]) != len(row["layouts"]):
            raise ValueError("Layer layout/metadata count differs")
        writes = {}
        for event in row["events"]:
            event_counts[event["kind"]] += 1
            if event["kind"] == "decoder_write":
                layer = event["layer"]
                if layer < 0 or layer >= len(row["slots"]):
                    raise ValueError("Invalid decoder event layer")
                destinations = event["destinations"]
                if len(destinations) != len(set(destinations)):
                    raise ValueError("Duplicate write destinations")
                writes.setdefault(layer, set()).update(destinations)
        counts["queries"] += 1
        counts["successful_queries"] += int(row["succeeded"])
        counts["cached_queries"] += int(row["has_cache"])
        counts["rgb_unchanged_queries"] += int(row.get("input_images_unchanged", False))
        for layer_idx, (slots, layout) in enumerate(zip(row["slots"], row["layouts"], strict=True)):
            if len(slots) != layout["length"] or len(slots) < 1 + 2 * patches:
                raise ValueError("Missing visual slots or layout length mismatch")
            stats = by_layer.setdefault(layer_idx, Counter())
            for position in range(1, 1 + 2 * patches):
                state = slots[position]
                counts["visual_slot_observations"] += 1
                stats["visual_slot_observations"] += 1
                if state["unknown_reason"] is not None:
                    if state["computation_query"] is not None or state["frame"] is not None:
                        raise ValueError("Unknown slot carries asserted computation/frame")
                    unknowns[state["unknown_reason"]] += 1
                    stats["unknown"] += 1
                    continue
                origin = state["computation_query"]
                if not isinstance(origin, int) or not 0 <= origin <= query:
                    raise ValueError("Invalid/future computation age")
                if state["computation_position"] != position or state["copies"]:
                    raise ValueError("Unobserved copy/reindex in official trace")
                camera = "primary" if position <= patches else "wrist"
                if state["frame"] != references.get((episode, origin, camera)):
                    raise ValueError("Source-frame provenance inconsistent")
                if origin == query:
                    if position not in writes.get(layer_idx, set()):
                        raise ValueError("Fresh slot has no observed decoder write")
                elif previous is None or layer_idx >= len(previous["slots"]) or (
                    state != previous["slots"][layer_idx][position]
                ):
                    raise ValueError("Old metadata changed without a proven write/copy")
                age = query - origin
                ages[age] += 1
                stats[f"age_{age}"] += 1
                if age >= 1:
                    counts["reused_slot_observations"] += 1
                    stats["reused"] += 1
                if age > 1:
                    counts["older_than_previous_query"] += 1
                    stats["older_than_previous_query"] += 1
        previous = row
    if not counts["queries"]:
        raise ValueError("No model queries")
    reused = counts["reused_slot_observations"]
    return {
        "counts": dict(counts), "age_histogram": dict(sorted(ages.items())),
        "unknown_reasons": dict(unknowns), "event_counts": dict(event_counts),
        "by_layer": {str(layer): dict(stats) for layer, stats in by_layer.items()},
        "max_age_queries": max(ages, default=None),
        "older_than_previous_fraction_of_reused": (
            counts["older_than_previous_query"] / reused if reused else None
        ),
        "loaded_sources": header["loaded_sources"],
        "scope": (
            "post-query visual slot/layer observations, repeated across queries; not unique tokens"
        ),
        "limitations": [
            "Known computation age is not fresh conditioning, neural safety or a boundary error.",
            "RGB references are not proved equal to separately refreshed geometry RGB/depth/pose.",
            "Instrumented single-episode diagnostics are not latency or statistical quality.",
            "Official cache-epoch states only; GeoReuse copies were intentionally not observed.",
        ],
    }


def build_report(root):
    root = Path(root)
    if (root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("Run incomplete/failed; preserve raw data without complete-run claims")
    path = root / "cache_slots.jsonl"
    with path.open() as handle:
        result = summarize_rows(json.loads(line) for line in handle)
    result["run_root"] = str(root)
    result["trace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = json.loads((root / "query_timing.manifest.json").read_text())
    if manifest["mode"] != "off" or manifest["temporal_frame_protocol"] != "cache-epoch" \
            or manifest.get("cache_slot_trace") is None:
        raise ValueError("Run manifest differs from observer protocol")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_report(args.run_root)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"counts": result["counts"], "max_age": result["max_age_queries"],
                      "older_fraction": result["older_than_previous_fraction_of_reused"]}))


if __name__ == "__main__":
    main()
