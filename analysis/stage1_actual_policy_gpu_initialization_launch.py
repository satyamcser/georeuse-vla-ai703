"""Guard, launch, and close out one declared GPU initialization witness."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
RUNS = ROOT / "runs"
MAX_JSON = 32 * 1024 * 1024
CACHE_DIRECTORIES = {
    "TMPDIR": "tmp",
    "PYTHONPYCACHEPREFIX": "cache/pycache",
    "XDG_CACHE_HOME": "cache/xdg",
    "XDG_CONFIG_HOME": "config/xdg",
    "HF_HOME": "cache/huggingface",
    "HF_HUB_CACHE": "cache/huggingface/hub",
    "TRANSFORMERS_CACHE": "cache/huggingface/transformers",
    "HF_MODULES_CACHE": "cache/huggingface/modules",
    "MPLCONFIGDIR": "config/matplotlib",
    "TORCH_HOME": "cache/torch",
    "TRITON_CACHE_DIR": "cache/triton",
    "CUDA_CACHE_PATH": "cache/cuda",
    "LIBERO_CONFIG_PATH": "config/libero",
}
MODEL_MODULES = (
    "configuration_prismatic.py",
    "modeling_prismatic.py",
    "processing_prismatic.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_json(path: Path, expected: str) -> dict:
    path = path.resolve()
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    if (
        not path.is_relative_to(ROOT)
        or before.st_size > MAX_JSON
        or hashlib.sha256(payload).hexdigest() != expected
        or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    ):
        raise ValueError("Stable pinned contained JSON required")
    return json.loads(payload)


def csv_rows(command: list[str]) -> list[list[str]]:
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=20)
    return [
        [field.strip() for field in line.split(",")]
        for line in result.stdout.splitlines()
        if line.strip()
    ]


def gpu_inventory() -> list[dict]:
    rows = csv_rows(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    return [
        {
            "index": int(index),
            "uuid": uuid,
            "name": name,
            "total_mib": int(total),
            "free_mib": int(free),
            "utilization_percent": int(utilization),
        }
        for index, uuid, name, total, free, utilization in rows
    ]


def compute_processes(gpu_uuid: str) -> list[int]:
    rows = csv_rows(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ]
    )
    return sorted(
        int(pid)
        for uuid, pid in rows
        if uuid == gpu_uuid and pid not in {"N/A", "[N/A]"}
    )


def selected_gpu(reference: dict) -> dict:
    matches = [
        row
        for row in gpu_inventory()
        if row["index"] == reference["selected_physical_gpu"]
        and row["uuid"] == reference["selected_gpu_uuid"]
        and row["name"] == reference["selected_gpu_name"]
    ]
    if len(matches) != 1:
        raise ValueError("Selected physical GPU identity changed")
    return matches[0]


def require_idle(reference: dict) -> dict:
    row = selected_gpu(reference)
    pids = compute_processes(row["uuid"])
    if pids != reference["required_prelaunch_compute_pids"]:
        raise ValueError("Selected physical GPU has compute occupants")
    if row["utilization_percent"] > reference["maximum_utilization_percent"]:
        raise ValueError("Selected physical GPU utilization exceeds declaration")
    if row["free_mib"] < reference["minimum_free_mib"]:
        raise ValueError("Selected physical GPU free memory is insufficient")
    return {**row, "compute_pids": pids}


def contained_environment(reference: dict, run_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": reference["selected_gpu_uuid"],
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            **{name: str(run_root / relative) for name, relative in CACHE_DIRECTORIES.items()},
        }
    )
    return env


def read_seed(pin: dict) -> bytes:
    path = Path(pin["path"])
    if path.resolve() != path or not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError("Contained regular initialization input required")
    if path.stat().st_size != pin["bytes"] or pin["bytes"] > MAX_JSON:
        raise ValueError("Bounded initialization input required")
    payload = path.read_bytes()
    if len(payload) != pin["bytes"] or hashlib.sha256(payload).hexdigest() != pin["sha256"]:
        raise ValueError("Initialization input differs from independent pin")
    return payload


def seed_run_environment(reference: dict, run_root: Path, env: dict[str, str]) -> None:
    """Create the pinned dynamic module cache and config before GPU launch."""
    checkpoint = Path(reference["checkpoint"])
    modules = Path(env["HF_MODULES_CACHE"])
    package = modules / "transformers_modules" / checkpoint.name
    runtime = reference["runtime_sources"]
    full_policy = reference["expected_sources"]
    payloads = {}
    for name in MODEL_MODULES:
        target = package / name
        copied = reference["prepared"]["copied"][name]
        if (
            copied["path"] != str(checkpoint / name)
            or runtime.get(str(target)) != copied["sha256"]
            or full_policy.get(str(target)) != copied["sha256"]
        ):
            raise ValueError("Exact run-local dynamic source pins required")
        payloads[target] = read_seed(copied)
    payloads[Path(env["LIBERO_CONFIG_PATH"]) / "config.yaml"] = read_seed(
        reference["libero_config"]
    )
    for directory in CACHE_DIRECTORIES.values():
        (run_root / directory).mkdir(parents=True, exist_ok=True)
    for directory in (modules, package.parent, package):
        directory.mkdir(parents=True, exist_ok=True)
        payloads[directory / "__init__.py"] = b""
    for path, payload in payloads.items():
        with path.open("xb") as sink:
            sink.write(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()

    reference = checked_json(args.reference, args.reference_sha256)
    if reference.get("schema") != "stage1-actual-policy-gpu-initialization-reference-v1":
        raise ValueError("GPU initialization reference required")
    if reference["selected_hostname"] != socket.gethostname():
        raise ValueError("Launch host differs from fresh inventory")
    launcher = Path(reference["launcher"]["path"])
    runner = Path(reference["runner"]["path"])
    if (
        launcher.resolve() != Path(__file__).resolve()
        or sha256(launcher) != reference["launcher"]["sha256"]
        or sha256(runner) != reference["runner"]["sha256"]
    ):
        raise ValueError("Pinned launcher or witness source changed")
    run_root = args.run_root.resolve()
    if run_root.parent != RUNS or str(run_root) != reference.get("run_root") or run_root.exists():
        raise ValueError("Fresh unique contained run root required")
    deadline = datetime.fromisoformat(reference["must_exit_by_utc"])
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    timeout = min(reference["maximum_runtime_seconds"], int(remaining))
    if timeout < 300:
        raise ValueError("At least five minutes must remain before the declared exit deadline")
    load_limit = 0.75 * (os.cpu_count() or 1)
    if os.getloadavg()[0] > load_limit:
        raise ValueError("Host one-minute CPU load exceeds 75% of actual cores")

    require_idle(reference)
    run_root.mkdir(parents=False)
    env = contained_environment(reference, run_root)
    seed_run_environment(reference, run_root, env)
    before = require_idle(reference)
    command = [
        sys.executable,
        str(runner),
        "--reference",
        str(args.reference),
        "--reference-sha256",
        args.reference_sha256,
        "--manifest",
        str(args.manifest),
        "--manifest-sha256",
        args.manifest_sha256,
        "--run-root",
        str(run_root),
    ]
    status = {
        "schema": "stage1-actual-policy-gpu-initialization-launch-v1",
        "host": reference["selected_host"],
        "hostname": socket.gethostname(),
        "physical_gpu": reference["selected_physical_gpu"],
        "gpu_uuid": reference["selected_gpu_uuid"],
        "reference_sha256": args.reference_sha256,
        "manifest_sha256": args.manifest_sha256,
        "prelaunch": before,
        "runner_command": command,
        "maximum_runtime_seconds": timeout,
        "must_exit_by_utc": reference["must_exit_by_utc"],
        "runner_exit_verified": False,
        "gpu_release_verified": False,
        "stage1_exit_certified": False,
    }
    started = time.monotonic()
    error = None
    try:
        with (run_root / "runner_stdout.txt").open("xb") as stdout, (
            run_root / "runner_stderr.txt"
        ).open("xb") as stderr:
            result = subprocess.run(
                command,
                cwd=ROOT / "repo",
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout,
                check=False,
            )
        status["runner_returncode"] = result.returncode
        status["runner_exit_verified"] = True
        if result.returncode != 0:
            raise RuntimeError(f"GPU witness exited with status {result.returncode}")
    except BaseException as caught:
        error = caught
        status["raised_type"] = type(caught).__name__
        status["raised_message"] = str(caught)
    finally:
        status["elapsed_seconds"] = time.monotonic() - started
        try:
            time.sleep(2)
            after = selected_gpu(reference)
            after["compute_pids"] = compute_processes(after["uuid"])
            status["post_exit"] = after
            status["gpu_release_verified"] = (
                status["runner_exit_verified"]
                and after["compute_pids"] == []
                and after["free_mib"] >= before["free_mib"] - 256
            )
            if not status["gpu_release_verified"]:
                raise ValueError("Runner exit did not release the selected physical GPU")
        except BaseException as caught:
            error = error or caught
            status.setdefault("cleanup_errors", []).append(f"{type(caught).__name__}: {caught}")
        witness = run_root / "witness.json"
        status["witness_sha256"] = sha256(witness) if witness.is_file() else None
        status["evidence_valid"] = (
            error is None
            and status["runner_exit_verified"]
            and status["gpu_release_verified"]
            and witness.is_file()
            and json.loads(witness.read_text()).get("evidence_valid") is True
        )
        with (run_root / "launch_status.json").open("x") as sink:
            json.dump(status, sink, indent=2, sort_keys=True, allow_nan=False)
            sink.write("\n")
    if error is not None:
        raise error
    print(json.dumps({"run_root": str(run_root), "evidence_valid": status["evidence_valid"]}))


if __name__ == "__main__":
    main()
