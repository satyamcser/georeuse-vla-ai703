"""Supervise one frozen comparison case inside an authorized lab project."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

from analysis.stage1_actual_policy_gpu_initialization_launch import (
    ROOT,
    contained_environment,
    require_idle,
)
from analysis.stage1_baseline_timing_report import require, strict_json
from analysis.stage1_matched_case_handoff import _read_pinned, _same_fields, validate_case_handoff
from analysis.stage1_matched_case_inputs import bind_case_inputs, check_fresh_preparation_audit
from analysis.stage1_matched_case_observation import observe_case_exit
from analysis.stage1_matched_case_receipt import SUPERVISOR_CASE_FIELDS, snapshot_evidence_manifest
from analysis.stage1_matched_memory import MEMORY_FILE, MEMORY_SCOPE, validate_memory_record
from baselines.vla_cache.run_libero_full_policy_baseline import checked_file, read_json, validate_inventory

ENGINEERING_GATES = frozenset({
    "1_actual_python_source_config",
    "2_private_bytes_installed_consumption",
    "3_processor_tokenizer_native_backend",
    "4_noninterference_ownership",
    "5_real_cli_file_effects",
    "6_staging_capacity_duration",
    "7_gpu_exit_mirror",
    "8_predeclared_matched_protocol",
})
WORKER = ROOT / "repo/analysis/stage1_matched_case_worker.py"
EVALUATOR_SETTING_FIELDS = {"env_img_res", "num_steps_wait", "num_open_loop_steps"}


def require_engineering_readiness(raw, pin):
    ledger = _read_pinned(raw, pin)
    require(
        ledger.get("schema") == "georeuse-stage1-gate-ledger-v1"
        and type(ledger.get("gates")) is dict and ledger["gates"].keys() == ENGINEERING_GATES,
        "The eight independently recorded Stage 1 gates are required",
    )
    open_gates = [name for name, verdict in ledger["gates"].items() if verdict != "PASS"]
    require(
        not open_gates and ledger.get("matched_inference_ready") is True,
        "Matched inference readiness is open: " + ", ".join(sorted(open_gates)),
    )


def _write(path, payload):
    with path.open("xb") as out:
        out.write(payload)
    return hashlib.sha256(payload).hexdigest()


def _json_bytes(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"


def supervise_matched_case(
    launch_bytes, launch_sha256, protocol_bytes, protocol_sha256, previous, *, clock=time.time,
):
    """Start and reap the one owned worker. The mirror builds the final receipt."""
    launch = _read_pinned(launch_bytes, launch_sha256)
    label = launch["label"]
    require(
        launch.get("schema") == "stage1-matched-supervisor-launch-v1"
        and launch.get("protocol_sha256") == protocol_sha256,
        "The launch declaration must bind the frozen comparison",
    )
    gate_pin = launch["gate_ledger"]
    require_engineering_readiness(checked_file(gate_pin).read_bytes(), gate_pin["sha256"])
    protocol = _read_pinned(protocol_bytes, protocol_sha256)
    validate_case_handoff(protocol_bytes, protocol_sha256, label, previous, now=clock())
    require(protocol.get("memory_scope") == MEMORY_SCOPE, "Matched CUDA allocator scope must be frozen")
    case = protocol["cases"][label]
    evaluator_settings = protocol["matched"].get("evaluator_settings")
    require(
        type(evaluator_settings) is dict and evaluator_settings.keys() == EVALUATOR_SETTING_FIELDS
        and all(type(value) is int and value >= 0 for value in evaluator_settings.values())
        and evaluator_settings["env_img_res"] > 0 and evaluator_settings["num_open_loop_steps"] > 0
        and all(_same_fields(row, {"evaluator_settings": evaluator_settings})
                for row in protocol["cases"].values()),
        "The matched resolution, settle steps and action cadence must be frozen for every case",
    )
    device = launch["device"]
    require(
        _same_fields(device, {
            "selected_host": protocol["host"],
            "selected_hostname": socket.gethostname(),
            "selected_gpu_uuid": protocol["physical_uuid"],
            "required_prelaunch_compute_pids": [],
            "maximum_utilization_percent": 5,
        }),
        "Launch device differs from the comparison and permitted idle-host policy",
    )
    name = device["selected_gpu_name"]
    if "RTX 3090" in name:
        # A budget previously validated for the actual frozen case is required
        # on the smaller device. Initialization-only memory evidence is separate.
        qualification = launch["memory_qualification"]
        memory = _read_pinned(checked_file(qualification).read_bytes(), qualification["sha256"])
        workload = {
            "case": {key: value for key, value in case.items() if key not in SUPERVISOR_CASE_FIELDS},
            "checkpoint_manifest_sha256": protocol["checkpoint_manifest_sha256"],
            "input_manifest_sha256": protocol["input_manifest_sha256"],
        }
        require(
            _same_fields(memory, {
                "workload_sha256": hashlib.sha256(_json_bytes(workload)).hexdigest(),
                "physical_uuid": protocol["physical_uuid"],
                "matched_inference_completed": True, "case_fits": True,
            }),
            "RTX 3090 requires measured capacity for the exact matched case",
        )
        minimum = 23_000
    else:
        require("A6000" in name, "An admissible A6000 or qualified RTX 3090 is required")
        minimum = 37_000
    require(type(device.get("minimum_free_mib")) is int and device["minimum_free_mib"] >= minimum,
            "Device memory floor is below the matched policy")

    opts = bind_case_inputs(
        protocol_bytes, protocol_sha256, label, previous, now=clock(),
        preparation_bytes=checked_file(launch["preparation"]).read_bytes(),
        checkpoint_manifest_bytes=checked_file(launch["checkpoint_manifest"]).read_bytes(),
        input_manifest_bytes=checked_file(launch["input_manifest"]).read_bytes(),
        private_options=launch["private_options"],
    )
    preparation_audit = launch["preparation_integrity"]
    check_fresh_preparation_audit(
        opts["prepared"], case["preparation_sha256"],
        _read_pinned(checked_file(preparation_audit).read_bytes(), preparation_audit["sha256"]),
    )
    worker = checked_file(launch["worker"])
    interpreter = checked_file(launch["interpreter"])
    runtime_pin = launch["runtime"]
    runtime = _read_pinned(checked_file(runtime_pin).read_bytes(), runtime_pin["sha256"])
    expected_worker = WORKER
    if runtime.get("source_overlay") is not None:
        overlay = Path(runtime["source_overlay"])
        require(
            overlay == overlay.resolve() and overlay.is_dir() and overlay.name == "overlay"
            and overlay.parent.parent == ROOT / "runs",
            "The source overlay must be contained in its unique project packet",
        )
        expected_worker = overlay / "analysis/stage1_matched_case_worker.py"
    require(worker == expected_worker, "Only the pinned GeoReuse worker entry is supported")
    require(os.access(ROOT, os.W_OK), "Writable owned project required")
    inventory = {
        "inventory": launch["inventory"],
        "host_suffix": protocol["host"].rsplit(".", 1)[-1],
        "physical_uuid": protocol["physical_uuid"],
    }

    def immediate_guard():
        validate_inventory(inventory, clock())
        require(os.getloadavg()[0] <= 0.75 * len(os.sched_getaffinity(0)), "Host CPU load exceeds 75%")
        return require_idle(device)

    immediate_guard()
    job = Path(case["run_root"])
    require(job.resolve() == job and job.parent == ROOT / "runs", "Contained case root required")
    job.mkdir(exist_ok=False)
    environment = contained_environment(device, job)
    environment.pop("PYTHONPATH", None)
    environment.update(
        MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(device["selected_physical_gpu"]),
        WANDB_MODE="disabled", HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false",
    )
    child_plan = {
        "run_root": str(job), "case": label, "protocol_sha256": protocol_sha256,
        "deadline_epoch": min(protocol["deadline_epoch"], clock() + case["upper_bound_seconds"]),
        "gate_ledger": gate_pin, "device": device, "inventory": inventory,
        "private_options": opts, "runtime": launch["runtime"],
    }
    plan_path = job / "worker-plan.json"
    plan_sha = _write(plan_path, _json_bytes(child_plan))
    with (job / "runner_stdout.txt").open("xb") as stdout, (job / "runner_stderr.txt").open("xb") as stderr:
        prelaunch = immediate_guard()
        start = clock()
        validate_case_handoff(protocol_bytes, protocol_sha256, label, previous, now=start)
        try:
            child = subprocess.Popen(
                [str(interpreter), str(worker), str(plan_path), plan_sha],
                env=environment, cwd=ROOT / "repo", stdout=stdout, stderr=stderr,
            )
        except OSError as error:
            _write(job / "worker-spawn-error.json", _json_bytes({
                "error": str(error), "worker_started": False, "protocol_sha256": protocol_sha256,
            }))
            raise
        try:
            observation, observation_sha = observe_case_exit(
                protocol_bytes, protocol_sha256, label, previous, child=child,
                started_at_epoch=start, device_reference=device, prelaunch=prelaunch, clock=clock,
            )
            _write(job / "supervisor-observation.json", observation)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
    result = json.loads(observation)
    if (
        result["runner_returncode"] == 0 and result["own_runner_exited"]
        and result["gpu_release_verified"] and not result["timed_out"] and not result["errors"]
    ):
        evidence = Path(opts["evidence_root"])
        ownership = strict_json((evidence / "matched-ownership-status.json").read_bytes())
        policy = strict_json((evidence / "matched-policy-status.json").read_bytes())
        require(
            _same_fields(ownership, {"initializer_calls": 1, "private_reads_verified": 2, "errors": []})
            and _same_fields(policy, {"cleanup_errors": [], "raised_type": None})
            and _same_fields(policy.get("python", {}), {"closed": True, "valid": True})
            and _same_fields(policy.get("policy", {}), {"closed": True, "valid": True, "reads": 2}),
            "Matched worker did not close verified Python and policy observers",
        )
        validate_memory_record(
            (evidence / MEMORY_FILE).read_bytes(),
            label=label, protocol_sha256=protocol_sha256, physical_uuid=protocol["physical_uuid"],
            runner_pid=result["runner_pid"],
        )
        manifest, _ = snapshot_evidence_manifest(opts["evidence_root"], job)
        _write(job / "remote-evidence-manifest.json", manifest)
    return {
        "run_root": str(job), "observation_sha256": observation_sha,
        "runner_returncode": result["runner_returncode"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("launch", "protocol", "previous"):
        parser.add_argument(f"--{name}", required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    launch_pin = {"path": args.launch, "sha256": args.launch_sha256}
    protocol_pin = {"path": args.protocol, "sha256": args.protocol_sha256}
    previous_document = read_json({"path": args.previous, "sha256": args.previous_sha256})
    require(type(previous_document) is dict, "Pinned preceding-receipt book required")
    previous = {}
    for label, pair in previous_document.items():
        require(type(pair) is dict and set(pair) == {"receipt", "manifest"},
                "Each previous case must bind its mirrored receipt and manifest")
        previous[label] = (
            checked_file(pair["receipt"]).read_bytes(), pair["receipt"]["sha256"],
            checked_file(pair["manifest"]).read_bytes(),
        )
    result = supervise_matched_case(
        checked_file(launch_pin).read_bytes(), args.launch_sha256,
        checked_file(protocol_pin).read_bytes(), args.protocol_sha256, previous,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
