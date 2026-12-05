"""Reap an owned comparison runner and sample its physical GPU after exit."""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import time

from analysis.stage1_actual_policy_gpu_initialization_launch import (
    compute_processes,
    selected_gpu,
)
from analysis.stage1_baseline_timing_report import integer, require
from analysis.stage1_matched_case_handoff import _read_pinned, _same_fields, validate_case_handoff
from analysis.stage1_matched_case_receipt import case_identity


def observe_case_exit(
    protocol_bytes,
    protocol_sha256,
    label,
    previous,
    *,
    child,
    started_at_epoch,
    device_reference,
    prelaunch,
    clock=time.time,
):
    """Produce pinned observation bytes for the caller to persist, including failures.

    The caller owns this Popen child and has already run the applicable launch
    guards. This function only waits on that object, never accepts a raw PID,
    and does not start a process or grant launch authorization.
    """
    require(type(child) is subprocess.Popen, "Owned subprocess object required")
    validate_case_handoff(protocol_bytes, protocol_sha256, label, previous, now=started_at_epoch)
    protocol = _read_pinned(protocol_bytes, protocol_sha256)
    identity = case_identity(protocol, protocol_sha256, label)
    require(
        _same_fields(device_reference, {
            "selected_host": identity["host"],
            "selected_hostname": socket.gethostname(),
            "selected_gpu_uuid": identity["physical_uuid"],
        })
        and _same_fields(prelaunch, {
            "uuid": identity["physical_uuid"],
            "index": device_reference["selected_physical_gpu"],
            "name": device_reference["selected_gpu_name"],
            "compute_pids": [],
        })
        and integer(prelaunch.get("free_mib"), minimum=1),
        "Prelaunch snapshot or selected host differs from the frozen case",
    )
    deadline = min(
        protocol["deadline_epoch"],
        started_at_epoch + protocol["cases"][label]["upper_bound_seconds"],
    )
    observation = {
        **identity,
        "schema": "stage1-matched-supervisor-observation-v1",
        "runner_pid": child.pid,
        "started_at_epoch": started_at_epoch,
        "hostname": device_reference["selected_hostname"],
        "prelaunch": prelaunch,
        "own_runner_exited": False,
        "runner_returncode": None,
        "timed_out": False,
        "gpu_release_verified": False,
        "errors": [],
    }
    try:
        child.wait(timeout=max(0, deadline - clock() - 5))
    except subprocess.TimeoutExpired:
        observation["timed_out"] = True
        observation["errors"].append("Owned runner exceeded its case budget")
        # Popen handles the already-exited race using its own child identity.
        child.kill()
        try:
            child.wait(timeout=min(5, max(0, deadline - clock())))
        except subprocess.TimeoutExpired:
            observation["errors"].append("Owned runner exit could not be confirmed after timeout")

    if child.returncode is not None:
        observation.update(
            own_runner_exited=True,
            runner_returncode=child.returncode,
            runner_exited_at_epoch=clock(),
        )
        try:
            gpu = selected_gpu(device_reference)
            pids = compute_processes(gpu["uuid"])
            observation["post_exit"] = {
                **gpu,
                "host": identity["host"],
                "physical_uuid": gpu["uuid"],
                "compute_pids": pids,
                "observed_at_epoch": clock(),
            }
            # Match the initialization supervisor's release check. Recheck
            # idle utilization and capacity independently before another launch.
            observation["gpu_release_verified"] = (
                gpu["uuid"] == identity["physical_uuid"]
                and not pids and gpu["free_mib"] >= prelaunch["free_mib"] - 256
            )
            if not observation["gpu_release_verified"]:
                observation["errors"].append("Selected GPU release was not verified")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            observation["errors"].append(
                f"GPU release observation failed: {type(error).__name__}: {error}"
            )
    raw = json.dumps(observation, sort_keys=True, allow_nan=False).encode()
    return raw, hashlib.sha256(raw).hexdigest()
