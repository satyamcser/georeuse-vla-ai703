"""Offline candidate-pool audit; geometry eligibility is not neural reuse safety."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.stage1_temporal_trace_report import summarize_rows
from georeuse.geometry import TokenCorrespondence
from georeuse.transport import build_georeuse_transport_plan


def load_correspondence(path: Path) -> TokenCorrespondence:
    data = json.loads(path.read_text())
    source = np.asarray(data["source_token_indices"], dtype=np.int64)
    count = source.size
    target = np.asarray(data["target_token_indices"], dtype=np.int64)
    valid = np.asarray(data["valid_mask"], dtype=np.bool_)
    indices = np.asarray(data["valid_source_token_indices"], dtype=np.int64)
    if not np.array_equal(source, np.arange(count)):
        raise ValueError("source indices must be canonical dense patch indices")
    if target.shape != source.shape or valid.shape != source.shape:
        raise ValueError("correspondence lengths disagree")
    if not np.array_equal(indices, np.flatnonzero(valid)):
        raise ValueError("valid source indices disagree with mask")
    if np.any(target[valid] < 0) or np.any(target[valid] >= count):
        raise ValueError("valid target out of range")
    pixels = np.full((count, 2), np.nan)
    points = np.full((count, 3), np.nan)
    pixels[indices] = np.asarray(data["valid_target_pixels"], dtype=float).reshape(-1, 2)
    points[indices] = np.asarray(data["valid_world_points_m"], dtype=float).reshape(-1, 3)
    return TokenCorrespondence(source, target, np.zeros((count, 2)), pixels, points, valid)


def audit_record(record: dict, correspondence: TokenCorrespondence) -> dict:
    count = len(correspondence.source_token_indices)
    selection = record["selection_summary"]

    # A 180-degree rotation maps dense row-major patch id p to N - 1 - p.
    def raw_ids(key: str) -> set[int]:
        ids = selection[key]
        if any(not isinstance(p, int) or p < 0 or p >= count for p in ids):
            raise ValueError(f"invalid patch ids: {key}")
        return {count - 1 - p for p in ids}

    candidates = raw_ids("remaining_patch_ids")
    attention = raw_ids("top_attention_patch_ids")
    if candidates & attention:
        raise ValueError("post-attention candidates intersect attention exclusion")
    if len(candidates) != selection["remaining_patch_count"]:
        raise ValueError("candidate count mismatch")
    if len(attention) != selection["top_attention_count"]:
        raise ValueError("attention count mismatch")
    if set(record["candidate_patch_ids_raw"]) != candidates:
        raise ValueError("raw patch orientation mismatch")
    restricted = build_georeuse_transport_plan(
        correspondence, candidate_source_tokens=sorted(candidates)
    )
    recorded = record["geometry_join_summary"]
    for field in (
        "same_token_reuse_count",
        "transported_token_count",
        "recompute_count",
        "collision_recompute_count",
    ):
        if getattr(restricted, field) != recorded[field]:
            raise ValueError(f"saved join does not reproduce: {field}")
    expanded = build_georeuse_transport_plan(correspondence)
    source_attention_excluded = build_georeuse_transport_plan(
        correspondence, candidate_source_tokens=sorted(set(range(count)) - attention)
    )

    def allowed(plan):
        return [d for d in plan.decisions if d.reusable and d.target_token_index not in attention]

    old = allowed(restricted)
    new = allowed(expanded)
    conservative = allowed(source_attention_excluded)
    old_targets = {d.target_token_index for d in old}
    new_targets = {d.target_token_index for d in new}
    conservative_targets = {d.target_token_index for d in conservative}
    extras = [d for d in new if d.source_token_index not in candidates]
    # Outside both remaining and attention sets implies rejected by static selection.
    nonstatic = [d for d in extras if d.source_token_index not in attention]
    gains = new_targets - old_targets
    lost = old_targets - new_targets
    return {
        "query_index": record["query_index"],
        "stream": record["stream"],
        "patch_count": count,
        "restricted_source_candidates": len(candidates),
        "restricted_eligible_targets": len(old_targets),
        "all_source_eligible_targets": len(new_targets),
        "all_source_collision_recompute": expanded.collision_recompute_count,
        "additional_origins_outside_post_attention_pool": len(extras),
        "additional_nonstatic_origins": len(nonstatic),
        "additional_nonstatic_moved_origins": sum(
            d.source_token_index != d.target_token_index for d in nonstatic
        ),
        "additional_attention_excluded_origins": len(extras) - len(nonstatic),
        "target_gains": len(gains),
        "target_losses_from_expansion": len(lost),
        "net_eligible_target_change": len(gains) - len(lost),
        "source_attention_excluded_eligible_targets": len(conservative_targets),
        "source_attention_excluded_gains": len(conservative_targets - old_targets),
        "source_attention_excluded_losses": len(old_targets - conservative_targets),
        "source_attention_excluded_nonstatic_origins": sum(
            d.source_token_index not in candidates for d in conservative
        ),
        "source_attention_excluded_pairs_raw": [
            [d.source_token_index, d.target_token_index] for d in conservative
        ],
        "target_gain_ids_raw": sorted(gains),
        "target_loss_ids_raw": sorted(lost),
        "nonstatic_source_ids_raw": sorted(d.source_token_index for d in nonstatic),
    }


def build_report(run_root: Path) -> dict:
    exit_path = run_root / "exit_code.txt"
    if exit_path.exists() and int(exit_path.read_text()) != 0:
        raise ValueError("diagnostic did not complete successfully")
    trace = run_root / "vla_cache_same_frame_geometry_trace.jsonl"
    records = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    seen = set()
    rows = []
    skipped = []
    inputs = {trace}
    if exit_path.exists():
        inputs.add(exit_path)
    manifest_path = run_root / "query_timing.manifest.json"
    protocol = "historical faithful-upstream; no corrected-protocol inference"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        protocol = manifest["temporal_frame_protocol"]
        if protocol not in {"cache-epoch", "faithful-upstream"}:
            raise ValueError("unknown temporal protocol in manifest")
        inputs.add(manifest_path)
    temporal_path = run_root / "temporal_frames.jsonl"
    temporal_counts = None
    if temporal_path.exists():
        temporal_counts = summarize_rows(
            [json.loads(line) for line in temporal_path.read_text().splitlines() if line.strip()]
        )
        if (
            protocol == "cache-epoch"
            and temporal_counts["previous_differs_from_cache_epoch_samples"]
        ):
            raise ValueError("corrected diagnostic does not match cache epoch")
        inputs.add(temporal_path)
    for record in records:
        if record["status"] != "ok":
            skipped.append({"query_index": record["query_index"], "stream": record["stream"]})
            continue
        key = record["query_index"], record["stream"]
        if key in seen:
            raise ValueError("duplicate query/stream; multi-episode file association is ambiguous")
        seen.add(key)
        path = run_root / f"geometry_correspondence_query_{key[0]:04d}_{key[1]}.json"
        inputs.add(path)
        rows.append(audit_record(record, load_correspondence(path)))
    if not rows:
        raise ValueError("no complete geometry records")
    by_stream = defaultdict(list)
    for row in rows:
        by_stream[row["stream"]].append(row)
    fields = [k for k, v in rows[0].items() if isinstance(v, int) and k != "query_index"]
    return {
        "scope": "saved same-query geometry, OFFLINE candidate eligibility only",
        "temporal_protocol": protocol,
        "verified_temporal_counts": temporal_counts,
        "run_root": str(run_root),
        "records": rows,
        "skipped_records": skipped,
        "input_sha256": {
            str(p.relative_to(run_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(inputs)
        },
        "streams": {
            s: {
                "record_count": len(group),
                "means": {k: sum(row[k] for row in group) / len(group) for k in fields},
            }
            for s, group in sorted(by_stream.items())
        },
        "limitations": [
            "Single-episode diagnostic, not quality/latency evidence; see protocol and provenance.",
            "All-source expansion changes the collision pool: losses are preserved, not hidden.",
            "Recorded attention exclusions applied after collisions, matching existing order.",
            "Attention ranking is from prior-query attentions, not fresh current-query attention.",
            "Static selection has top-k budget: exclusion alone does not prove visual instability.",
            "Attention-origin candidates are counted separately, not endorsed for runtime reuse.",
            "Nonstatic means source INDEX outside current static/attention masks; "
            "not old-frame motion.",
            "KV age/availability, coherence, position and hidden-state error unmeasured.",
            "No wrist-risk fallback applied: counts are opportunities, not production reuse.",
            "Geometry validity is not a safe-neural-reuse oracle, FLOPs saving or speedup.",
        ],
    }


def markdown(report: dict) -> str:
    lines = [
        "# Geometry Candidate-Pool Opportunity Audit",
        "",
        f"Run: `{report['run_root']}`.",
        f"Temporal protocol: `{report['temporal_protocol']}`.",
        "",
        "Offline replay of saved same-query correspondences and post-attention masks.",
        "The existing restricted join is reproduced exactly before expanding the source pool.",
        "",
        "| Stream | Calls | Restricted targets | All-source targets | Gains | Losses | "
        "Nonstatic origins | Nonstatic moved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stream, data in report["streams"].items():
        m = data["means"]
        lines.append(
            f"| {stream} | {data['record_count']} | "
            + " | ".join(
                f"{m[k]:.2f}"
                for k in (
                    "restricted_eligible_targets",
                    "all_source_eligible_targets",
                    "target_gains",
                    "target_losses_from_expansion",
                    "additional_nonstatic_origins",
                    "additional_nonstatic_moved_origins",
                )
            )
            + " |"
        )
    lines += ["", "## Limits", ""] + [f"- {note}" for note in report["limitations"]]
    lines += [
        "",
        "## Source-Attention-Excluded Shadow Pool",
        "",
        "A separate offline pool excludes attention indices at both source and target.",
        "This is a diagnostic comparison, not a validated production policy.",
        "",
        "| Stream | Eligible targets | Gains | Losses | Additional nonstatic origins |",
        "|---|---:|---:|---:|---:|",
    ]
    for stream, data in report["streams"].items():
        m = data["means"]
        lines.append(
            f"| {stream} | "
            + " | ".join(
                f"{m[k]:.2f}"
                for k in (
                    "source_attention_excluded_eligible_targets",
                    "source_attention_excluded_gains",
                    "source_attention_excluded_losses",
                    "source_attention_excluded_nonstatic_origins",
                )
            )
            + " |"
        )
    if report["verified_temporal_counts"]:
        lines += ["", "## Joint Temporal Trace", "", json.dumps(report["verified_temporal_counts"])]
    lines += [
        "",
        "## Next Experiment",
        "",
        "Collect geometry plus selection on corrected cache-epoch queries, with source-slot",
        "age/availability and both-camera attention/risk exclusions. Keep protocols distinct.",
        "Measure hidden-state/action error at candidate boundaries in shadow mode, then",
        "preregister a separate expanded-pool control before quality/latency runs.",
        "Do not simply replace remaining_patch_ids with all patches in production.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output-stem", required=True, type=Path)
    args = parser.parse_args()
    report = build_report(args.run_root)
    report["library_sha256"] = {
        name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
        for name in ("georeuse/transport/geometric_plan.py", "georeuse/geometry/projection.py")
    }
    report["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output_stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    args.output_stem.with_suffix(".md").write_text(markdown(report))
    print(json.dumps(report["streams"], indent=2))


if __name__ == "__main__":
    main()
