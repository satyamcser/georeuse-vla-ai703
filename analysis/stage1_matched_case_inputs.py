"""Bind the evaluator inputs to the frozen case before the guarded connection."""

from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath

from analysis.stage1_baseline_timing_report import require
from analysis.stage1_matched_case_handoff import _read_pinned, _same_fields, validate_case_handoff
from analysis.stage1_matched_case_receipt import SUPERVISOR_CASE_FIELDS

AUDITED_COPY_PROPERTIES = (
    "source_tree_full_hashes_valid", "source_regular_files_only", "source_unchanged_after_copy",
    "private_tree_full_hashes_valid", "private_regular_files_only", "private_link_count_one",
    "private_distinct_source_inodes", "stage_membership_exact", "private_copy_materialized",
)


def check_fresh_preparation_audit(prepared, prepared_sha256, audit):
    plan = prepared["plan"]
    require(
        _same_fields(audit, {
            "schema": "stage1-private-copy-integrity-audit-v1", "evidence_valid": True,
            "prepared_sha256": prepared_sha256, "staging_root": plan["staging_root"],
            "checkpoint": plan["checkpoint"], "private_copy_bytes": plan["copy_bytes"],
            "private_file_count": len(prepared["copied"]), "source_file_count": len(plan["source_files"]),
            "actual_policy_initialized": False, "gpu_used": False,
        })
        and all(audit.get(name) is True for name in AUDITED_COPY_PROPERTIES),
        "Fresh pre-initialize integrity audit does not match the declared private copy",
    )


def _same_json(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False,
    )


def bind_case_inputs(
    protocol_bytes, protocol_sha256, label, previous, *,
    now, preparation_bytes, checkpoint_manifest_bytes, input_manifest_bytes, private_options,
):
    """Verify the shared and case-specific inputs. The caller still owns launch gates."""
    validate_case_handoff(protocol_bytes, protocol_sha256, label, previous, now=now)
    protocol = _read_pinned(protocol_bytes, protocol_sha256)
    case = protocol["cases"][label]
    prepared = _read_pinned(preparation_bytes, case["preparation_sha256"])
    checkpoint = _read_pinned(checkpoint_manifest_bytes, protocol["checkpoint_manifest_sha256"])
    inputs = _read_pinned(input_manifest_bytes, protocol["input_manifest_sha256"])
    return bind_declared_inputs(case, prepared, checkpoint, inputs, private_options)


def bind_declared_inputs(case, prepared, checkpoint, inputs, private_options):
    """Check immutable runtime inputs after a caller has declared its run scope."""
    plan = prepared.get("plan")
    require(
        prepared.get("valid") is True and type(plan) is dict
        and _same_fields(plan, {"staging_root": case["private_checkpoint_root"]}),
        "Case preparation does not bind its frozen private checkpoint root",
    )
    require(
        type(checkpoint.get("source")) is str and type(checkpoint.get("source_files")) is dict
        and bool(checkpoint["source_files"])
        and _same_json({key: plan.get(key) for key in checkpoint}, checkpoint),
        "Case must use the frozen shared checkpoint source and file manifest",
    )
    expected_case = {name: value for name, value in case.items() if name not in SUPERVISOR_CASE_FIELDS}
    actual_case = private_options.get("case")
    require(
        _same_json(actual_case, expected_case),
        "Evaluator options do not match the frozen case",
    )
    root = PurePosixPath(private_options["evidence_root"])
    require(
        ".." not in root.parts and root.is_relative_to(case["run_root"])
        and str(root) != case["run_root"],
        "Evaluator evidence must stay in the frozen case run root",
    )

    task_keys = {str(task) for task in case["task_ids"]}
    fingerprints = inputs.get("state_fingerprints")
    files = inputs.get("initial_state_files")
    pins = inputs.get("initial_state_file_pins")
    require(
        type(fingerprints) is dict and fingerprints.keys() == task_keys
        and type(files) is dict and files.keys() == task_keys
        and type(pins) is dict and all(type(path) is str and path in pins for path in files.values())
        and _same_json(private_options.get("expected_states"), fingerprints)
        and _same_fields(private_options, {"initial_state_files": files})
        and type(private_options.get("input_file_pins")) is dict
        and _same_fields(private_options["input_file_pins"], pins),
        "Evaluator initial states and file pins differ from the frozen input manifest",
    )
    query_pins = private_options.get("expected_query_sources")
    require(type(query_pins) is dict and bool(query_pins), "Pinned timing sources required")
    query_bytes = (json.dumps(query_pins, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    require(
        hashlib.sha256(query_bytes).hexdigest() == case["query_source_pins_sha256"],
        "Evaluator timing sources differ from the frozen query pins",
    )
    require("prepared" not in private_options, "Preparation is supplied only by the pinned record")
    return {**private_options, "prepared": prepared}
