"""Check the frozen three-condition protocol and verified prior-case receipts offline."""

from __future__ import annotations

import hashlib
import math
import uuid
from pathlib import PurePosixPath

from analysis.stage1_baseline_timing_report import integer, require, sha256, strict_json

LABELS = ("full-inference", "cache", "georeuse")
RUNS = PurePosixPath("/rhome/satyam/projects/georeuse-vla/runs")
LAB_HOSTS = {f"143.248.201.{suffix}" for suffix in (81, 79, 68, 80, 82, 28, 62)}
CONDITIONS = {
    "full-inference": (False, "faithful-upstream", "off", False),
    "cache": (True, "faithful-upstream", "off", False),
    "georeuse": (True, "cache-epoch", "kv-transport-inline-filter-dynamic-wrist-risk", True),
}
TIMING = {
    "boundary": "get_action",
    "clock": "perf_counter_ns",
    "synchronize": "before-and-after",
    "process_warmup_queries": 3,
    "task_warmup_queries": 2,
}


def _read_pinned(raw, expected):
    require(
        type(raw) is bytes and sha256(expected) and hashlib.sha256(raw).hexdigest() == expected,
        "Independent evidence digest mismatch",
    )
    value = strict_json(raw)
    require(type(value) is dict, "Evidence must be a JSON object")
    return value


def _epoch(value):
    return (type(value) is int and value > 0) or (
        type(value) is float and math.isfinite(value) and value > 0
    )


def _gpu_uuid(value):
    if type(value) is not str or not value.startswith("GPU-"):
        return False
    try:
        return str(uuid.UUID(value[4:])) == value[4:]
    except ValueError:
        return False


def _run_root(value):
    if not isinstance(value, str):
        return False
    path = PurePosixPath(value)
    return str(path) == value and path.parent == RUNS and path.name not in ("", ".", "..")


def _same_fields(actual, expected):
    return all(type(actual.get(key)) is type(value) and actual[key] == value
               for key, value in expected.items())


def _validate_protocol(protocol):
    require(
        protocol.get("schema") == "stage1-matched-handoff-v1"
        and protocol.get("scope") in ("engineering-smoke", "matched-engineering")
        and protocol.get("order") == list(LABELS),
        "Three predeclared sequential engineering conditions are required",
    )
    require(
        type(protocol.get("host")) is str and protocol["host"] in LAB_HOSTS
        and _gpu_uuid(protocol.get("physical_uuid")),
        "A permitted host and one explicit physical GPU UUID are required",
    )
    declared, deadline = protocol.get("declared_at_epoch"), protocol.get("deadline_epoch")
    require(_epoch(declared) and _epoch(deadline) and declared < deadline, "Invalid frozen run window")
    timing = protocol.get("timing")
    require(type(timing) is dict and timing.keys() == TIMING.keys() and _same_fields(timing, TIMING),
            "Common synchronization, query boundary and warmup must be frozen")
    for field in ("checkpoint_manifest_sha256", "input_manifest_sha256"):
        require(sha256(protocol.get(field)), f"Required frozen input digest: {field}")

    matching = protocol.get("matched")
    require(type(matching) is dict, "Missing shared task/seed/state declaration")
    tasks, trials = matching.get("task_ids"), matching.get("num_trials_per_task")
    states = matching.get("initial_state_indices")
    require(
        matching.get("task_suite_name") == "libero_spatial"
        and integer(matching.get("seed"))
        and type(tasks) is list and tasks and all(integer(task) for task in tasks)
        and len(set(tasks)) == len(tasks)
        and integer(trials, minimum=1)
        and type(states) is list and len(states) == trials and all(integer(index) for index in states)
        and all(index == expected for expected, index in enumerate(states))
        and integer(matching.get("episode_records"))
        and matching["episode_records"] == len(tasks) * trials,
        "Invalid matched LIBERO task, seed, state or episode denominator",
    )
    inputs = {
        key: matching[key] for key in (
            "task_suite_name", "seed", "task_ids", "initial_state_indices",
            "num_trials_per_task", "episode_records",
        )
    }
    cases = protocol.get("cases")
    require(type(cases) is dict and set(cases) == set(LABELS), "Exact condition set required")
    roots, prepared = set(), set()
    for label, (cache, temporal, mode, defer) in CONDITIONS.items():
        case = cases[label]
        require(
            type(case) is dict and _same_fields(case, {
                "label": label, "use_vla_cache": cache, "temporal_frame_protocol": temporal,
                "georeuse_cache_mode": mode, "defer_geometry_correspondence": defer,
                **inputs,
            })
            and all(integer(task) for task in case["task_ids"])
            and all(integer(state) for state in case["initial_state_indices"]),
            f"Condition treatment or matched input differs: {label}",
        )
        require(
            _run_root(case.get("run_root")) and _run_root(case.get("private_checkpoint_root"))
            and case["run_root"] != case["private_checkpoint_root"]
            and not {case["run_root"], case["private_checkpoint_root"]} & roots
            and sha256(case.get("preparation_sha256"))
            and case["preparation_sha256"] not in prepared,
            "Distinct run and fresh private checkpoint preparations are required",
        )
        require(integer(case.get("upper_bound_seconds"), minimum=1), "Missing per-case run budget")
        require(sha256(case.get("query_source_pins_sha256")), "Missing per-case source declaration")
        roots.update((case["run_root"], case["private_checkpoint_root"]))
        prepared.add(case["preparation_sha256"])
    require(
        sum(case["upper_bound_seconds"] for case in cases.values()) <= deadline - declared,
        "All case budgets must fit in the frozen window",
    )


def _validate_receipts(protocol, protocol_sha256, required, previous, now):
    require(type(previous) is dict and set(previous) == set(required),
            "Exactly the preceding conditions must have verified receipts")
    declared, deadline = protocol["declared_at_epoch"], protocol["deadline_epoch"]
    cases = protocol["cases"]
    last_end = declared
    query_digests = {}
    for name in required:
        packed = previous[name]
        require(
            type(packed) is tuple and len(packed) == 3,
            "Pinned receipt and mirror manifest bytes required",
        )
        raw_receipt, receipt_sha256, mirror_manifest = packed
        receipt = _read_pinned(raw_receipt, receipt_sha256)
        case = cases[name]
        require(
            _same_fields(receipt, {
                "schema": "stage1-matched-case-receipt-v1",
                "label": name, "protocol_sha256": protocol_sha256,
                "host": protocol["host"], "physical_uuid": protocol["physical_uuid"],
                "run_root": case["run_root"], "private_checkpoint_root": case["private_checkpoint_root"],
                "preparation_sha256": case["preparation_sha256"], "runner_returncode": 0,
                "own_runner_exited": True, "gpu_released": True, "connection_evidence_valid": True,
            }),
            f"Previous condition does not match its declaration or release evidence: {name}",
        )
        start = receipt.get("started_at_epoch")
        exit_time = receipt.get("runner_exited_at_epoch")
        verified = receipt.get("verified_at_epoch")
        require(
            _epoch(start) and _epoch(exit_time) and _epoch(verified)
            and last_end <= start < exit_time <= verified <= min(now, deadline)
            and verified - start <= case["upper_bound_seconds"]
            and integer(receipt.get("runner_pid"), minimum=1),
            f"Previous case chronology or runner evidence missing: {name}",
        )
        require(
            type(mirror_manifest) is bytes and bool(mirror_manifest)
            and hashlib.sha256(mirror_manifest).hexdigest()
            == receipt.get("mirrored_evidence_manifest_sha256"),
            f"Previous case mirrored evidence manifest differs: {name}",
        )
        manifest = strict_json(mirror_manifest)
        require(
            type(manifest) is dict and sha256(manifest.get("queries.jsonl")),
            f"Previous case mirrored timing trace is missing: {name}",
        )
        query_digests[name] = manifest["queries.jsonl"]
        last_end = verified
    return query_digests


def validate_case_handoff(protocol_bytes, protocol_sha256, label, previous, *, now):
    """Bind prior verified receipt bytes. This does not inspect or authorize a live GPU.

    Each previous value contains receipt bytes, their independently recorded
    digest and the verified mirror manifest bytes. The supervisor must verify
    the files, exit and release before emitting a receipt.
    """
    protocol = _read_pinned(protocol_bytes, protocol_sha256)
    _validate_protocol(protocol)
    require(label in LABELS, "Undeclared condition")
    index = LABELS.index(label)
    required = LABELS[:index]
    declared, deadline = protocol["declared_at_epoch"], protocol["deadline_epoch"]
    cases = protocol["cases"]
    require(
        _epoch(now) and declared <= now < deadline
        and now + sum(cases[name]["upper_bound_seconds"] for name in LABELS[index:]) <= deadline,
        "Remaining matched cases do not fit the frozen window",
    )
    _validate_receipts(protocol, protocol_sha256, required, previous, now)
    return {
        "handoff_valid": True,
        "label": label,
        "protocol_sha256": protocol_sha256,
        "previous_conditions": list(required),
        "run_root": cases[label]["run_root"],
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
    }


def validate_completed_handoff(protocol_bytes, protocol_sha256, receipts, *, now):
    """Recover expected trace hashes only from all three verified completions."""
    protocol = _read_pinned(protocol_bytes, protocol_sha256)
    _validate_protocol(protocol)
    require(_epoch(now) and protocol["declared_at_epoch"] <= now, "Invalid report observation time")
    return protocol, _validate_receipts(protocol, protocol_sha256, LABELS, receipts, now)
