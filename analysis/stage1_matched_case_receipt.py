"""Build a case receipt from a pinned supervisor observation and verified mirror."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path, PurePosixPath

from analysis.stage1_baseline_input_audit import tree_pins
from analysis.stage1_baseline_timing_report import integer, require, sha256, strict_json
from analysis.stage1_matched_case_handoff import (
    LABELS,
    _epoch,
    _read_pinned,
    _same_fields,
    _validate_receipts,
    validate_case_handoff,
)
from analysis.stage1_matched_memory import MEMORY_FILE, MEMORY_SCOPE, validate_memory_record

REQUIRED_FILES = frozenset({
    "case.json",
    "entry-status.json",
    "private-entry-status.json",
    "queries.jsonl",
    "query-source-pins.json",
    "timing-report.json",
})
SUPERVISOR_CASE_FIELDS = frozenset({
    "run_root", "private_checkpoint_root", "preparation_sha256",
    "upper_bound_seconds", "query_source_pins_sha256",
})


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def case_identity(protocol, protocol_sha256, label):
    case = protocol["cases"][label]
    return {
        "label": label,
        "protocol_sha256": protocol_sha256,
        "host": protocol["host"],
        "physical_uuid": protocol["physical_uuid"],
        "run_root": case["run_root"],
        "private_checkpoint_root": case["private_checkpoint_root"],
        "preparation_sha256": case["preparation_sha256"],
    }


def snapshot_evidence_manifest(evidence_root, run_root, *, required_files=REQUIRED_FILES):
    """Hash the finished evaluator evidence before transferring the mirror."""
    root = Path(evidence_root)
    run = Path(run_root)
    require(
        root == root.resolve()
        and run == run.resolve()
        and root != run and root.is_relative_to(run) and root.is_dir()
        and not any(path.is_symlink() for path in root.rglob("*")),
        "Evidence must be a contained directory tree without symlinks",
    )
    pins = tree_pins(root, run)
    require(required_files <= pins.keys(), "Incomplete evaluator evidence")
    require(not any(path.is_symlink() for path in root.rglob("*")), "Evidence gained a symlink")
    raw = json.dumps({name: pin["sha256"] for name, pin in pins.items()}, sort_keys=True).encode()
    return raw, _digest(raw)


def _mirror_evidence(manifest, mirrored):
    require(
        type(mirrored) is dict and manifest.keys() == mirrored.keys()
        and REQUIRED_FILES <= manifest.keys(),
        "Incomplete or unexpected mirrored evidence file set",
    )
    for name, digest in manifest.items():
        path = PurePosixPath(name)
        require(
            path.parts and not path.is_absolute() and ".." not in path.parts
            and str(path) == name and sha256(digest),
            "Expected canonical relative evidence path and SHA-256 digest",
        )
        raw = mirrored[name]
        require(
            type(raw) is bytes and _digest(raw) == digest,
            f"Mirrored evidence digest mismatch: {name}",
        )


def build_case_receipt(
    protocol_bytes,
    protocol_sha256,
    label,
    previous,
    *,
    observation_bytes,
    observation_sha256,
    manifest_bytes,
    manifest_sha256,
    mirrored,
    clock=time.time,
):
    """Return a handoff receipt after checking already-observed exit and evidence.

    The caller supplies independently pinned output from the process owner and
    the manifest collected from the finished run. This function starts no
    process, reads no GPU, and writes no files.
    """
    observation = _read_pinned(observation_bytes, observation_sha256)
    validate_case_handoff(
        protocol_bytes, protocol_sha256, label, previous, now=observation.get("started_at_epoch"),
    )
    protocol = _read_pinned(protocol_bytes, protocol_sha256)
    case = protocol["cases"][label]
    identity = case_identity(protocol, protocol_sha256, label)
    require(
        _same_fields(observation, {
            **identity,
            "schema": "stage1-matched-supervisor-observation-v1",
            "runner_returncode": 0,
            "own_runner_exited": True,
            "timed_out": False,
        }) and integer(observation.get("runner_pid"), minimum=1),
        "Owned runner exit or condition identity was not verified",
    )
    exit_time = observation.get("runner_exited_at_epoch")
    post = observation.get("post_exit")
    require(
        observation.get("gpu_release_verified") is True
        and observation.get("errors") == []
        and _epoch(exit_time) and observation["started_at_epoch"] < exit_time
        and type(post) is dict
        and _same_fields(post, {"host": identity["host"], "physical_uuid": identity["physical_uuid"],
                                "compute_pids": []})
        and _epoch(post.get("observed_at_epoch")) and exit_time <= post["observed_at_epoch"],
        "GPU release observation is missing, premature, occupied or for a different device",
    )

    manifest = _read_pinned(manifest_bytes, manifest_sha256)
    _mirror_evidence(manifest, mirrored)
    if protocol.get("memory_scope") == MEMORY_SCOPE:
        require(MEMORY_FILE in mirrored, "Mirrored worker CUDA memory record required")
        validate_memory_record(
            mirrored[MEMORY_FILE], label=label, protocol_sha256=protocol_sha256,
            physical_uuid=protocol["physical_uuid"], runner_pid=observation["runner_pid"],
        )
    expected_case = {key: value for key, value in case.items() if key not in SUPERVISOR_CASE_FIELDS}
    actual_case = strict_json(mirrored["case.json"])
    require(
        json.dumps(actual_case, sort_keys=True) == json.dumps(expected_case, sort_keys=True),
        "Mirrored evaluator case differs from the frozen declaration",
    )
    require(
        manifest["query-source-pins.json"] == case["query_source_pins_sha256"],
        "Mirrored query source declaration changed",
    )
    private = strict_json(mirrored["private-entry-status.json"])
    entry = strict_json(mirrored["entry-status.json"])
    timing = strict_json(mirrored["timing-report.json"])
    require(
        type(private) is dict and _same_fields(private, {
            "connection_evidence_valid": True, "checkpoint_consumption_verified": True,
            "closed": True, "reads": 2,
        })
        and type(entry) is dict and _same_fields(entry, {
            "evaluation_completed": True, "evidence_valid": True,
        })
        and type(entry.get("observer_status")) is dict
        and _same_fields(entry["observer_status"], {"label": label, "valid": True, "closed": True})
        and type(timing) is dict and _same_fields(timing, {
            "label": label, "seed": case["seed"], "episode_records": case["episode_records"],
            "trace_contract_valid": True,
        }),
        "Private checkpoint consumption or complete timing evidence was not verified",
    )
    verified = clock()
    require(_epoch(verified) and post["observed_at_epoch"] <= verified,
            "Verification clock precedes observed GPU release")
    receipt = {
        **identity,
        "schema": "stage1-matched-case-receipt-v1",
        "runner_pid": observation["runner_pid"],
        "runner_returncode": 0,
        "own_runner_exited": True,
        "gpu_released": True,
        "connection_evidence_valid": True,
        "started_at_epoch": observation["started_at_epoch"],
        "runner_exited_at_epoch": exit_time,
        "verified_at_epoch": verified,
        "supervisor_observation_sha256": observation_sha256,
        "mirrored_evidence_manifest_sha256": manifest_sha256,
    }
    raw = json.dumps(receipt, sort_keys=True, allow_nan=False).encode()
    current = (raw, _digest(raw), manifest_bytes)
    _validate_receipts(
        protocol, protocol_sha256, LABELS[:LABELS.index(label) + 1],
        {**previous, label: current}, verified,
    )
    return current
