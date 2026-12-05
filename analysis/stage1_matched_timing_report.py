"""Validate matched timing rows from a separately guarded three-condition run."""

import hashlib

from analysis.stage1_baseline_timing_report import latency_summary, require, strict_json, validate_trace
from analysis.stage1_matched_case_handoff import LABELS, validate_completed_handoff
from analysis.stage1_matched_memory import MEMORY_FILE, MEMORY_SCOPE, validate_memory_record


def validate_georeuse_trace(rows, case, expected_sources, expected_states):
    """Check the candidate declaration, then reuse the pinned timing-row rules."""
    require(isinstance(case, dict), "Case must be an object")
    require(
        case.get("label") == "georeuse"
        and case.get("use_vla_cache") is True
        and case.get("georeuse_cache_mode") == "kv-transport-inline-filter-dynamic-wrist-risk"
        and case.get("temporal_frame_protocol") == "cache-epoch"
        and case.get("defer_geometry_correspondence") is True,
        "Unsupported GeoReuse candidate declaration",
    )
    require(
        isinstance(rows, list)
        and all(isinstance(row, dict) and row.get("label") == "georeuse" for row in rows),
        "Trace must identify every original row as GeoReuse",
    )
    # The pinned baseline checker only handles labels used by the baseline entry.
    # Translate copies for its state, timing and denominator rules after checking
    # the original label on every row. Preserve GeoReuse semantics in the report.
    timing_case = {
        **case,
        "label": "cache",
        "temporal_frame_protocol": "faithful-upstream",
        "georeuse_cache_mode": "off",
    }
    report = validate_trace(
        [{**row, "label": "cache"} for row in rows],
        timing_case,
        expected_sources,
        expected_states,
    )
    return {**report, "label": "georeuse"}


def validate_matched_traces(traces, cases, expected_sources, expected_states):
    """Compare episode-level warmed means with one independent state book."""
    labels = LABELS
    for book in (traces, cases, expected_sources):
        require(
            isinstance(book, dict) and set(book) == set(labels),
            "Exactly three declared conditions are required",
        )
    base = cases["full-inference"]
    fields = ("seed", "task_ids", "initial_state_indices", "num_trials_per_task", "episode_records")
    require(isinstance(base, dict) and all(key in base for key in fields),
            "Full-inference declaration must include the planned episode identities")
    reports = {}
    for label in labels:
        case = cases[label]
        require(
            isinstance(case, dict)
            and case.get("label") == label
            and all(case.get(key) == base[key] for key in fields),
            "Predeclared condition or matched episode identities differ",
        )
        if label != "georeuse":
            require(
                case.get("defer_geometry_correspondence", False) is False,
                "Geometry deferral must be disabled in both baseline declarations",
            )
        validate = validate_georeuse_trace if label == "georeuse" else validate_trace
        reports[label] = validate(traces[label], case, expected_sources[label], expected_states)

    pairs = []
    for full, official, candidate in zip(
        *(reports[label]["episodes"] for label in labels), strict=True
    ):
        warmed = {
            label: episode["warmed_queries"]["mean_ms"]
            for label, episode in zip(labels, (full, official, candidate), strict=True)
        }
        pairs.append({
            "seed": full["seed"],
            "task_id": full["task_id"],
            "initial_state_index": full["initial_state_index"],
            "success": {
                label: episode["success"]
                for label, episode in zip(labels, (full, official, candidate), strict=True)
            },
            "warmed_mean_ms": warmed,
            "georeuse_minus_cache_ms": (
                warmed["georeuse"] - warmed["cache"]
                if warmed["georeuse"] is not None and warmed["cache"] is not None
                else None
            ),
        })
    deltas = [
        row["georeuse_minus_cache_ms"]
        for row in pairs if row["georeuse_minus_cache_ms"] is not None
    ]
    delta_distribution = latency_summary(deltas)
    delta_distribution["pairs"] = delta_distribution.pop("queries")
    return {
        "scope": "matched trace consistency; runner identity and GPU release are separate evidence",
        "stage1_exit_certified": False,
        "conditions": reports,
        "planned_pairs": base["episode_records"],
        "pairs_without_warmed_delta": len(pairs) - len(deltas),
        "paired_episode_warmed_delta": delta_distribution,
        "episodes": pairs,
    }


def report_frozen_comparison(
    protocol_bytes, protocol_sha256, receipts, trace_bytes, source_pin_bytes, input_manifest, *,
    now, memory_bytes=None,
):
    """Report only evidence associated with the frozen same-GPU comparison."""
    protocol, trace_digests = validate_completed_handoff(
        protocol_bytes, protocol_sha256, receipts, now=now,
    )
    require(
        type(input_manifest) is bytes
        and hashlib.sha256(input_manifest).hexdigest() == protocol["input_manifest_sha256"],
        "Matched input declaration changed",
    )
    inputs = strict_json(input_manifest)
    require(type(inputs) is dict and type(inputs.get("state_fingerprints")) is dict,
            "Input declaration lacks exact state fingerprints")
    for records in (trace_bytes, source_pin_bytes):
        require(type(records) is dict and set(records) == set(LABELS), "All three case records required")
    traces, sources = {}, {}
    for label in LABELS:
        raw = trace_bytes[label]
        require(
            type(raw) is bytes and hashlib.sha256(raw).hexdigest() == trace_digests[label],
            f"Mirrored timing trace differs: {label}",
        )
        pins = source_pin_bytes[label]
        require(
            type(pins) is bytes and hashlib.sha256(pins).hexdigest()
            == protocol["cases"][label]["query_source_pins_sha256"],
            f"Frozen query sources differ: {label}",
        )
        traces[label] = [strict_json(line) for line in raw.decode().splitlines()]
        sources[label] = strict_json(pins)
    report = validate_matched_traces(
        traces, protocol["cases"], sources, inputs["state_fingerprints"],
    )
    report.update({
        "matched_protocol_sha256": protocol_sha256,
        "physical_uuid": protocol["physical_uuid"],
        "host": protocol["host"],
        "engineering_scope": protocol["scope"],
        "paired_inference_interval": None,
        "uncertainty_scope": "Descriptive paired episode distribution; no frozen inferential interval",
    })
    if protocol.get("memory_scope") == MEMORY_SCOPE:
        require(type(memory_bytes) is dict and memory_bytes.keys() == set(LABELS),
                "Mirrored CUDA allocator records required for all conditions")
        report["cuda_memory"] = {}
        for label in LABELS:
            receipt, _, manifest = receipts[label]
            raw = memory_bytes[label]
            require(
                type(raw) is bytes and hashlib.sha256(raw).hexdigest() == strict_json(manifest).get(MEMORY_FILE),
                f"Mirrored CUDA allocator record differs: {label}",
            )
            report["cuda_memory"][label] = validate_memory_record(
                raw, label=label, protocol_sha256=protocol_sha256, physical_uuid=protocol["physical_uuid"],
                runner_pid=strict_json(receipt)["runner_pid"],
            )
    return report
