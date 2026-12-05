"""Join geometric proposals to PRE-query cache provenance; no neural safety claim."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from analysis.stage1_geometry_candidate_opportunity import build_report as geometry_report
from analysis.stage1_slot_trace_report import summarize_rows
from georeuse.experiments.vla_cache_rollout_geometry import _rotate_patch_id_180


def join_record(record, source_row, *, patches, candidates_raw):
    """source_row is the prior query's POST state, never the current POST state."""
    query, stream = record["query_index"], record["stream"]
    if source_row["query"] != query - 1 or not source_row["succeeded"]:
        raise ValueError("Missing successful PRE-query source state")
    if stream not in {"primary", "wrist"}:
        raise ValueError("Unsupported camera")
    grid = math.isqrt(patches)
    if grid * grid != patches or record["patch_count"] != patches:
        raise ValueError("Geometry/cache patch layout differs")
    camera = 0 if stream == "primary" else 1
    reference = source_row["frame_references"][camera]
    if (reference["episode"], reference["query"], reference["camera"]) != (
        source_row["episode"], query - 1, stream,
    ):
        raise ValueError("Geometry source query/camera reference differs")
    counts = Counter()
    layers = defaultdict(Counter)
    histogram = Counter()
    pairs = record["source_attention_excluded_pairs_raw"]
    if len({target for _, target in pairs}) != len(pairs):
        raise ValueError("Duplicate proposal destinations")
    for source, target in pairs:
        if any(type(p) is not int or not 0 <= p < patches for p in (source, target)):
            raise ValueError("Proposal patch outside layout")
        vla_patch = _rotate_patch_id_180(source, rows=grid, cols=grid)
        slot = 1 + camera * patches + vla_patch
        pool = "selected_footprint" if source in candidates_raw else "nonstatic_footprint"
        for layer, states in enumerate(source_row["slots"]):
            if slot >= len(states):
                raise ValueError("Missing source visual slot")
            state = states[slot]
            if state["unknown_reason"] is not None:
                category = "unknown"
            else:
                origin = state["computation_query"]
                if type(origin) is not int or not 0 <= origin <= query - 1:
                    raise ValueError("Future/invalid PRE-query source age")
                if state["copies"] or state["computation_position"] != slot:
                    raise ValueError("Unobserved copy in official source cache")
                frame = state["frame"]
                if frame is None or (frame["episode"], frame["query"], frame["camera"]) != (
                    source_row["episode"], origin, stream,
                ):
                    raise ValueError("Source slot camera/epoch inconsistent")
                if origin == query - 1 and frame != reference:
                    raise ValueError("Previous-query reference differs")
                age = query - 1 - origin
                category = "previous_query_epoch" if age == 0 else "older_epoch"
                histogram[age] += 1
            counts["proposal_layer_observations"] += 1
            counts[category] += 1
            counts[f"{pool}:{category}"] += 1
            layers[layer][category] += 1
            layers[layer][f"{pool}:{category}"] += 1
    return {
        "query_index": query, "stream": stream,
        "source_ledger_query": source_row["query"], "proposal_pairs": len(pairs),
        "counts": dict(counts), "age_relative_to_geometry_source": dict(sorted(histogram.items())),
        "by_layer": {str(layer): dict(values) for layer, values in layers.items()},
    }


def build_report(root):
    root = Path(root)
    if (root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("Incomplete/failed diagnostic")
    manifest = json.loads((root / "query_timing.manifest.json").read_text())
    if manifest["mode"] != "off" or manifest.get("cache_slot_trace") is None:
        raise ValueError("Official slot-instrumented diagnostic required")
    slot_path = root / "cache_slots.jsonl"
    slot_rows = [json.loads(line) for line in slot_path.read_text().splitlines() if line.strip()]
    validated = summarize_rows(slot_rows)
    header, *queries = slot_rows
    if any(row["episode"] != 0 for row in queries):
        raise ValueError("Single-episode geometry file association required")
    by_query = {row["query"]: row for row in queries}
    opportunity = geometry_report(root)
    if opportunity["temporal_protocol"] != "cache-epoch":
        raise ValueError("Corrected temporal protocol required")
    if len(opportunity["records"]) != 2 * (len(queries) - 1):
        raise ValueError("Incomplete two-camera geometry associations")
    trace = root / "vla_cache_same_frame_geometry_trace.jsonl"
    raw_records = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    candidates = {(r["query_index"], r["stream"]): set(r["candidate_patch_ids_raw"])
                  for r in raw_records if r["status"] == "ok"}
    records = []
    totals = defaultdict(Counter)
    for record in opportunity["records"]:
        key = record["query_index"], record["stream"]
        source = by_query.get(key[0] - 1)
        if source is None:
            raise ValueError("Geometry has no PRE-query ledger")
        joined = join_record(record, source, patches=header["patches_per_camera"],
                             candidates_raw=candidates[key])
        records.append(joined)
        totals[key[1]].update(joined["counts"])
    hashes = dict(opportunity["input_sha256"])
    hashes[slot_path.name] = hashlib.sha256(slot_path.read_bytes()).hexdigest()
    return {
        "run_root": str(root), "records": records,
        "streams": {stream: dict(counts) for stream, counts in totals.items()},
        "validated_slot_counts": validated["counts"], "input_sha256": hashes,
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "geometry_analyzer_sha256": hashlib.sha256(
            Path(__file__).with_name("stage1_geometry_candidate_opportunity.py").read_bytes()
        ).hexdigest(),
        "limitations": [
            "Repeated proposal/layer/query observations, NOT unique tokens or independent samples.",
            "Previous-query epoch equality is NOT geometry RGB/depth/pose or neural equality.",
            "Older epoch is NOT unsafe reuse, measured representation error or speedup evidence.",
            "Pool excludes source and target attention, with original collision ordering.",
            "Footprint partitions share the expanded collision pool; not restricted-plan counts.",
            "No wrist-risk fallback or policy intervention; no new GPU inference.",
            "Single official/cache-epoch episode; GeoReuse copy lineage was not observed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.run_root)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(report["streams"], sort_keys=True))


if __name__ == "__main__":
    main()
