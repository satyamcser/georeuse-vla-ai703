"""Run one arm of a separately authorized official VLA-Cache observer control."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

if not __package__:
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), "/rhome/satyam/projects/georeuse-vla/repo"]

from analysis.stage1_actual_policy_gpu_initialization_launch import (
    ROOT, compute_processes, contained_environment, require_idle, selected_gpu,
)
from analysis.stage1_baseline_timing_report import require, strict_json
from analysis.stage1_matched_case_handoff import LAB_HOSTS, _same_fields
from analysis.stage1_matched_case_inputs import bind_declared_inputs, check_fresh_preparation_audit
from analysis.stage1_matched_case_receipt import snapshot_evidence_manifest
from analysis.stage1_matched_case_worker import _run_policy_worker
from analysis.stage1_matched_memory import MEMORY_FILE, validate_memory_record
from baselines.vla_cache.run_libero_full_policy_baseline import checked_file, read_json, validate_inventory

MODES = ("off", "on")
SCOPE = "stage1-official-cache-observer-control-v1"
CONTROL_FILES = frozenset({
    "case.json", "entry-status.json", "manifest.json", "matched-memory.json",
    "matched-ownership-status.json", "matched-policy-status.json",
    "observer-control-capture.json", "private-entry-status.json", "queries.jsonl", "state-pins.json",
})


def _write(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as handle:
        handle.write(raw)
    return hashlib.sha256(raw).hexdigest()


def validate_plan(protocol, draft, mode, now):
    start, end = protocol.get("declared_at_epoch"), protocol.get("deadline_epoch")
    budget = protocol.get("arm_budget_seconds")
    require(
        protocol.get("schema") == SCOPE and protocol.get("execute") is True
        and protocol.get("order") == draft.get("order") == list(MODES) and mode in MODES
        and draft.get("scope") == "unfrozen official-cache observer control draft"
        and draft.get("gpu_launch_authorized") is False
        and draft.get("timing") == {"capture_cache_query_indices": [0, 1], "timing_claim": False}
        and protocol.get("host") in LAB_HOSTS
        and type(start) in (int, float) and type(end) in (int, float)
        and type(budget) is int and 0 < 2 * budget < 3600
        and start <= now and now + budget <= end and 0 < end - start <= 3600
        and (mode != "off" or now + 2 * budget <= end),
        "Explicit frozen two-arm observer control and bounded window required",
    )
    off, on = (draft["cases"][name] for name in MODES)
    require(
        off["case"] == on["case"] and _same_fields(off["case"], {
            "label": "cache", "use_vla_cache": True, "temporal_frame_protocol": "faithful-upstream",
            "georeuse_cache_mode": "off", "defer_geometry_correspondence": False,
            "task_suite_name": "libero_spatial", "task_ids": [0], "seed": 7,
            "initial_state_indices": [0], "num_trials_per_task": 1, "episode_records": 1,
            "evaluator_settings": {"env_img_res": 256, "num_steps_wait": 10, "num_open_loop_steps": 8},
        }),
        "Observer modes must use the same faithful task-zero cache workload",
    )
    roots = [Path(arm[name]) for arm in (off, on) for name in ("run_root", "private_checkpoint_root")]
    require(len(set(roots)) == 4 and all(path.parent == ROOT / "runs" and path == path.resolve() for path in roots),
            "Distinct contained case and private-copy roots required")


def launch_arm(protocol_pin, launch_pin):
    protocol, launch = read_json(protocol_pin), read_json(launch_pin)
    draft = read_json(protocol["draft"])
    mode, device = launch["mode"], protocol["device"]
    validate_plan(protocol, draft, mode, time.time())
    require(launch["protocol_sha256"] == protocol_pin["sha256"], "Arm does not bind the frozen protocol")
    arm = draft["cases"][mode]
    uuid = device["selected_gpu_uuid"]
    require(
        _same_fields(device, {
            "selected_host": protocol["host"], "selected_hostname": socket.gethostname(),
            "required_prelaunch_compute_pids": [], "maximum_utilization_percent": 5,
        })
        and "A6000" in device["selected_gpu_name"] and device["minimum_free_mib"] >= 37_000,
        "The current observer control requires a qualified idle A6000",
    )
    inventory = {
        "inventory": launch["inventory"], "host_suffix": protocol["host"].rsplit(".", 1)[-1],
        "physical_uuid": uuid,
    }
    validate_inventory(inventory, time.time())
    headroom = protocol.get("minimum_runtime_headroom_bytes")
    require(type(headroom) is int and headroom > 0, "Explicit runtime storage headroom required")

    off_capture = None
    if mode == "on":
        previous = launch["off_exit"]
        off_root = Path(draft["cases"]["off"]["run_root"])
        require(checked_file(previous) == off_root / "control-exit.json", "Wrong observer-off exit")
        receipt = read_json(previous)
        require(_same_fields(receipt, {
            "mode": "off", "protocol_sha256": protocol_pin["sha256"], "physical_uuid": uuid,
            "valid": True, "runner_returncode": 0, "gpu_release_verified": True,
        }), "Observer-off evidence and release must pass before observer-on")
        off_evidence = read_json(draft["cases"]["off"]["private_options"])["evidence_root"]
        manifest, digest = snapshot_evidence_manifest(off_evidence, off_root, required_files=CONTROL_FILES)
        require(digest == receipt["manifest_sha256"]
                and manifest == (off_root / "evidence-manifest.json").read_bytes(),
                "Observer-off evidence changed")
        off_capture = strict_json((Path(off_evidence) / "observer-control-capture.json").read_bytes())

    checkpoint_pin, input_pin = protocol["checkpoint_manifest"], protocol["input_manifest"]
    require(checkpoint_pin["sha256"] == draft["checkpoint_manifest_sha256"]
            and input_pin["sha256"] == draft["input_manifest_sha256"], "Shared control inputs changed")
    prepared = read_json(launch["preparation"])
    check_fresh_preparation_audit(prepared, launch["preparation"]["sha256"], read_json(launch["integrity"]))
    require(prepared["plan"]["checkpoint"] == arm["expected_private_checkpoint"], "Wrong private checkpoint")
    opts = bind_declared_inputs(
        {**arm["case"], "private_checkpoint_root": arm["private_checkpoint_root"], "run_root": arm["run_root"],
         "query_source_pins_sha256": arm["query_source_pins_sha256"]},
        prepared, read_json(checkpoint_pin), read_json(input_pin), read_json(arm["private_options"]),
    )
    # The common binder compares evaluator settings without the supervisory fields.
    require(opts["case"] == arm["case"], "Control case changed after input binding")
    interpreter, worker = checked_file(protocol["interpreter"]), checked_file(protocol["worker"])
    runtime = read_json(arm["runtime"])
    require(worker == Path(__file__).resolve() and worker.is_relative_to(Path(draft["source_overlay"]))
            and runtime["preimport_sources"].get(str(worker)) == protocol["worker"]["sha256"],
            "Observer control entry must use the pinned packet overlay")
    require(os.access(ROOT / "runs", os.W_OK), "Writable project required")
    job = Path(arm["run_root"])
    job.mkdir(exist_ok=False)
    environment = contained_environment(device, job)
    environment.pop("PYTHONPATH", None)
    environment.update(
        MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(device["selected_physical_gpu"]),
        WANDB_MODE="disabled", HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false",
    )
    deadline = min(protocol["deadline_epoch"], time.time() + protocol["arm_budget_seconds"])
    plan = {
        "schema": SCOPE, "mode": mode, "supervisor_pid": os.getpid(),
        "run_root": str(job), "case": "cache", "protocol_sha256": protocol_pin["sha256"],
        "deadline_epoch": deadline, "device": device, "inventory": inventory,
        "private_options": opts, "runtime": arm["runtime"],
    }
    plan_path = job / "control-worker-plan.json"
    plan_sha = _write(plan_path, plan)
    with (job / "runner_stdout.txt").open("xb") as stdout, (job / "runner_stderr.txt").open("xb") as stderr:
        validate_inventory(inventory, time.time())
        require(os.getloadavg()[0] <= 0.75 * len(os.sched_getaffinity(0)), "Host CPU load exceeds 75%")
        filesystem = os.statvfs(job)
        require(filesystem.f_bavail * filesystem.f_frsize >= headroom, "Control staging headroom fell")
        pre = require_idle(device)
        child = subprocess.Popen([str(interpreter), str(worker), "--worker", str(plan_path), plan_sha],
                                 cwd=ROOT / "repo", env=environment, stdout=stdout, stderr=stderr)
        try:
            _write(job / "control-start.json", {"supervisor_pid": os.getpid(), "runner_pid": child.pid,
                                                "mode": mode, "prelaunch": pre, "deadline_epoch": deadline})
            child.wait(timeout=max(0, deadline - time.time() - 5))
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
    result = {
        "mode": mode, "protocol_sha256": protocol_pin["sha256"], "physical_uuid": uuid,
        "runner_pid": child.pid, "runner_returncode": child.returncode, "timed_out": timed_out,
        "gpu_release_verified": False, "valid": False,
    }
    try:
        post = selected_gpu(device)
        result["post_exit"] = {**post, "compute_pids": compute_processes(uuid)}
        result["gpu_release_verified"] = (not result["post_exit"]["compute_pids"]
                                          and post["free_mib"] >= pre["free_mib"] - 256)
        require(not timed_out and child.returncode == 0 and result["gpu_release_verified"],
                "Control runner exit or GPU release failed")
        evidence = Path(opts["evidence_root"])
        capture = strict_json((evidence / "observer-control-capture.json").read_bytes())
        ownership = strict_json((evidence / "matched-ownership-status.json").read_bytes())
        policy = strict_json((evidence / "matched-policy-status.json").read_bytes())
        require(_same_fields(capture, {"valid": True, "mode": mode, "profiler_restored": True})
                and _same_fields(ownership, {"initializer_calls": 1, "private_reads_verified": 2, "errors": []})
                and _same_fields(policy, {"cleanup_errors": [], "raised_type": None})
                and _same_fields(policy.get("python", {}), {"closed": True, "valid": True})
                and _same_fields(policy.get("policy", {}), {"closed": True, "valid": True, "reads": 2}),
                "Observer control policy, capture or cleanup evidence incomplete")
        validate_memory_record((evidence / MEMORY_FILE).read_bytes(), label="cache",
                               protocol_sha256=protocol_pin["sha256"], physical_uuid=uuid, runner_pid=child.pid)
        if off_capture is not None:
            from analysis.stage1_observer_control_capture import compare_control

            paired = compare_control(off_capture, capture)
            _write(evidence / "observer-control-pair.json", paired)
            result["exact_parity"] = paired["exact_parity"]
        manifest, digest = snapshot_evidence_manifest(opts["evidence_root"], job, required_files=CONTROL_FILES)
        with (job / "evidence-manifest.json").open("xb") as handle:
            handle.write(manifest)
        result.update(valid=True, manifest_sha256=digest)
    except Exception as error:  # Retain failed runs as well as successful controls.
        result["error"] = f"{type(error).__name__}: {error}"
    _write(job / "control-exit.json", result)
    return result


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        path, digest = sys.argv[2:]
        plan = read_json({"path": path, "sha256": digest})
        job = Path(path).resolve().parent
        require(plan["schema"] == SCOPE and plan["mode"] in MODES and plan["case"] == "cache"
                and plan["supervisor_pid"] == os.getppid() and job == Path(plan["run_root"])
                and job.parent == ROOT / "runs", "Owned observer control worker plan required")
        return _run_policy_worker(job, plan, observer_control_mode=plan["mode"])
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "launch"):
        parser.add_argument(f"--{name}", required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    result = launch_arm({"path": args.protocol, "sha256": args.protocol_sha256},
                        {"path": args.launch, "sha256": args.launch_sha256})
    print(json.dumps(result, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
