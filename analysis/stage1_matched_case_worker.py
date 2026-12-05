"""Run the pinned private policy case handed off by the comparison supervisor."""

from __future__ import annotations

import importlib
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

if not __package__:
    sys.path[:0] = [
        str(Path(__file__).resolve().parents[1]), "/rhome/satyam/projects/georeuse-vla/repo",
    ]

from analysis.stage1_actual_policy_gpu_initialization_launch import (
    CACHE_DIRECTORIES,
    ROOT,
    compute_processes,
    require_idle,
    seed_run_environment,
    selected_gpu,
)
from analysis.stage1_baseline_timing_report import require
from analysis.stage1_matched_case_handoff import LAB_HOSTS
from analysis.stage1_matched_gpu_supervisor import require_engineering_readiness
from analysis.stage1_matched_memory import MEMORY_FILE, MEMORY_SCOPE
from baselines.vla_cache.run_libero_full_policy_baseline import (
    MODULES,
    checked_file,
    contained,
    dynamic_cache_guard,
    read_json,
    validate_inventory,
    write_json,
)


def run_worker(pin):
    job = contained(str(Path(pin["path"]).parent))
    require(job.parent == ROOT / "runs", "Supervisor-owned case directory required")
    plan = read_json(pin)
    require(plan["run_root"] == str(job), "Worker plan does not bind its case directory")
    gate = plan["gate_ledger"]
    require_engineering_readiness(checked_file(gate).read_bytes(), gate["sha256"])
    return _run_policy_worker(job, plan)


def _run_policy_worker(job, plan, *, observer_control_mode=None):
    """Shared policy preparation after the caller-specific launch checks pass."""
    device = plan["device"]
    inventory = plan["inventory"]
    require(
        device["selected_host"] in LAB_HOSTS
        and device["selected_hostname"] == socket.gethostname()
        and device["selected_gpu_uuid"] == inventory["physical_uuid"]
        == os.environ.get("CUDA_VISIBLE_DEVICES")
        and os.environ.get("MUJOCO_EGL_DEVICE_ID") == str(device["selected_physical_gpu"])
        and all(os.environ.get(name) == "1" for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
        )),
        "Worker must inherit the declared device and offline single-thread environment",
    )
    for key, relative in CACHE_DIRECTORIES.items():
        path = job / relative
        require(path.resolve() == path and os.environ.get(key) == str(path),
                f"Worker cache or config path escaped the case: {key}")
    sys.dont_write_bytecode = True
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]
    tempfile.tempdir = os.environ["TMPDIR"]
    runtime = read_json(plan["runtime"])
    python_ref = read_json(runtime["python_reference"])
    policy = read_json(runtime["policy_options"])
    requirements = read_json(runtime["loader_requirements"])
    consumption = read_json(runtime["consumption_reference"])
    tokenizer_state = checked_file(runtime["tokenizer_state"])
    require("tokenizer_state_reference" not in policy, "Explicit independent tokenizer file required")
    policy["tokenizer_state_reference"] = tokenizer_state.read_text()
    private_options = plan["private_options"]
    require(private_options["case"]["label"] == plan["case"], "Worker case declaration changed")
    config = runtime["libero_config"]

    def check_window_and_host():
        require(time.time() < plan["deadline_epoch"], "Frozen case deadline passed")
        require(os.getloadavg()[0] <= 0.75 * len(os.sched_getaffinity(0)), "Host CPU load exceeds 75%")

    check_window_and_host()
    validate_inventory(inventory, time.time())
    require_idle(device)
    preparation = private_options["prepared"]
    seed_run_environment({
        "checkpoint": preparation["plan"]["checkpoint"], "prepared": preparation,
        "runtime_sources": policy["runtime_sources"], "expected_sources": policy["expected_sources"],
        "libero_config": runtime["libero_config_seed"],
    }, job, os.environ)
    require(
        config["path"] == str(Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"),
        "Worker LIBERO file must be pinned inside the case",
    )
    dynamic = {
        "dynamic_cache_root": os.environ["HF_MODULES_CACHE"],
        "dynamic_cache_files": runtime["dynamic_cache_files"],
    }
    dynamic_cache_guard(dynamic)
    checked_file(config)
    for path, digest in runtime["preimport_sources"].items():
        checked_file({"path": path, "sha256": digest})
    required_modules = set(MODULES) | {
        row["module"] for section in ("classes", "endpoints") for row in python_ref[section].values()
    } | {"baselines.vla_cache.run_libero_matched_policy"}
    require(
        required_modules == runtime["module_files"].keys()
        and all(runtime["preimport_sources"].get(pin["path"]) == pin["sha256"]
                for pin in runtime["module_files"].values())
        and all(runtime["preimport_sources"].get(path) == digest
                for path, digest in python_ref["sources"].items()),
        "Complete pre-import source and module declaration required",
    )
    require(
        str(Path(__file__).resolve()) in runtime["preimport_sources"],
        "Actual worker source must be pinned by the case",
    )
    upstream_dir = contained(runtime["upstream_dir"])
    search = [contained(path) for path in runtime["import_paths"]]
    require(upstream_dir in search and all(path.is_dir() for path in search),
            "Pinned upstream import directories required")
    os.chdir(upstream_dir)
    sys.path[:0] = [str(path) for path in search]
    if runtime.get("source_overlay") is not None:
        overlay = contained(runtime["source_overlay"])
        require(
            overlay == Path(__file__).resolve().parents[1] and overlay in search
            and overlay.name == "overlay" and overlay.parent.parent == ROOT / "runs",
            "Worker source does not match the declared packet overlay",
        )
        experiment_package = importlib.import_module("georeuse.experiments")
        experiment_package.__path__.insert(0, str(overlay / "georeuse/experiments"))
    from georeuse.experiments.contained_import_logging import (
        contained_robosuite_logging,
        validate_loaded_robosuite_logger,
    )

    with contained_robosuite_logging(job / "import-logs"):
        upstream = "experiments.robot.libero.run_libero_eval"
        ordered = (upstream, *sorted(required_modules - {upstream}))
        modules = {name: importlib.import_module(name) for name in ordered}
    validate_loaded_robosuite_logger(job / "import-logs")
    for name, module in modules.items():
        expected = checked_file(runtime["module_files"][name])
        require(Path(module.__file__).resolve() == expected, f"Wrong imported module: {name}")
    from baselines.vla_cache.run_libero_matched_policy import run_matched_policy_case

    runner = modules["baselines.vla_cache.run_libero_subset_eval"]
    sys.argv[:] = [str(Path(runner.__file__).resolve()), *runtime["runner_argv"]]
    args = runner.parse_args()
    require(args.openvla_oft_dir.resolve() == upstream_dir, "Evaluator upstream root changed")
    settings = private_options["case"]["evaluator_settings"]
    require(
        all(type(getattr(args, name, None)) is int and getattr(args, name) == value
            for name, value in settings.items()),
        "Evaluator resolution, settle steps or action cadence changed",
    )

    def guard_initialize():
        check_window_and_host()
        # The supervisor has already checked a fresh seven-host inventory on
        # launch. This immediate local recheck follows the CPU import and
        # checkpoint hash work, which can outlast that inventory's TTL.
        require_idle(device)
        dynamic_cache_guard(dynamic)
        checked_file(config)

    def guard_runtime():
        check_window_and_host()
        gpu = selected_gpu(device)
        require(all(pid == os.getpid() for pid in compute_processes(gpu["uuid"])),
                "Foreign compute process joined the selected GPU")
        dynamic_cache_guard(dynamic)
        checked_file(config)

    result = run_matched_policy_case(
        modules, args, private_options, python_reference=python_ref, policy_options=policy,
        consumption_reference=consumption, loader_requirements=requirements,
        guard_initialize=guard_initialize, guard_runtime=guard_runtime, record_root=job,
        observer_control_mode=observer_control_mode,
    )
    if result is None or (type(result) is int and result == 0):
        cuda = modules["torch"].cuda
        write_json(Path(private_options["evidence_root"]) / MEMORY_FILE, {
            "scope": MEMORY_SCOPE, "device": "cuda:0", "label": plan["case"],
            "protocol_sha256": plan["protocol_sha256"], "physical_uuid": device["selected_gpu_uuid"],
            "runner_pid": os.getpid(), "peak_allocated_bytes": cuda.max_memory_allocated(0),
            "peak_reserved_bytes": cuda.max_memory_reserved(0),
        })
    return result


if __name__ == "__main__":
    require(len(sys.argv) == 3, "Expected the pinned supervisor worker plan")
    raise SystemExit(run_worker({"path": sys.argv[1], "sha256": sys.argv[2]}))
