"""Build a host-bound declaration for one original GPU policy initialization."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REMOTE_REPO = Path("/rhome/satyam/projects/georeuse-vla/repo")
RUNNER = REPO / "analysis/stage1_actual_policy_gpu_initialization_witness.py"
LAUNCHER = REPO / "analysis/stage1_actual_policy_gpu_initialization_launch.py"
CPU_WITNESS_HELPER = REPO / "analysis/stage1_actual_policy_cpu_initialization_witness.py"
BASE_REFERENCE = (
    REPO / "analysis/stage1_actual_policy_cpu_initialization_reference_v4_20261017.json"
)
BASE_REFERENCE_SHA256 = "52eeec23c72edadaf095d09b10e277703b4103d2401830b2b0af7e45415b6ac4"
V6_REFERENCE = REPO / "analysis/stage1_actual_policy_gpu_initialization_reference_20261026T0001Z.json"
V6_REFERENCE_SHA256 = "7dbcf9ec17e709c086b77adbc1066a69bd3646e2f0e22228de793184483ebd7e"
LAYOUT_SOURCE = Path("georeuse/experiments/baseline_checkpoint_layout.py")
V6_LAYOUT_SHA256 = "4f79e866374d7a29f9eca826b1174d80b510bde605c2849be500ab743935dd9e"
DEFAULT_FRESH_INPUTS = {
    "prepared": (
        REPO
        / "artifacts/remote/stage1-actual-policy-private-20261014T1213Z/preparation-status.json",
        "e1ca2e0179cd184fd9a66349cff72059de77706213782356d21888622c1b9659",
    ),
    "requirements": (
        REPO / "analysis/stage1_actual_policy_loader_requirements_20261014T1213Z.json",
        "e35350664af744bfab56674495d9a1af299fba7073d8cf046a832dc514979dfc",
    ),
    "consumption": (
        REPO / "analysis/stage1_actual_policy_consumption_reference_20261014T1213Z.json",
        "2d869e597a1918140aa1f421f2078b92efa8ebaedde5f2726f238dc9f1b60280",
    ),
    "weights": (
        REPO / "analysis/stage1_actual_policy_weight_references_20261014T1220Z.json",
        "9a23d33053349037c9f65f86bcd5ee57d97c06ffda74c2af156d9d54520d3b0e",
    ),
    "integrity": (
        REPO / "analysis/stage1_private_copy_integrity_20261017T1053Z.json",
        "f5d9a5d10a93c2556502b7418afbf799d0fe47f23f079bbb52b283dced939548",
    ),
}
ALLOWED_HOSTS = {
    "143.248.201.81",
    "143.248.201.79",
    "143.248.201.68",
    "143.248.201.80",
    "143.248.201.82",
    "143.248.201.28",
    "143.248.201.62",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind_run_cache_sources(reference: dict, run_root: Path) -> dict:
    """Relocate the three pinned dynamic modules for one new witness root."""
    from analysis.stage1_actual_policy_gpu_initialization_launch import CACHE_DIRECTORIES, MODEL_MODULES

    runs = REMOTE_REPO.parent / "runs"
    if run_root.parent != runs or run_root.name == "..":
        raise ValueError("Unique direct witness run root required")
    checkpoint = Path(reference["checkpoint"])
    if run_root == checkpoint.parent:
        raise ValueError("Witness and private-copy roots must be separate")
    module_tree = Path("transformers_modules") / checkpoint.name
    old_package = REMOTE_REPO.parent / "cache/huggingface/modules" / module_tree
    new_package = run_root / CACHE_DIRECTORIES["HF_MODULES_CACHE"] / module_tree
    old_paths = {str(old_package / name) for name in MODEL_MODULES}
    result = {**reference, "run_root": str(run_root)}
    for key in ("runtime_sources", "expected_sources"):
        sources = dict(reference[key])
        if {path for path in sources if Path(path).is_relative_to(old_package)} != old_paths:
            raise ValueError("Exact archived dynamic module source set required")
        for name in MODEL_MODULES:
            digest = sources.pop(str(old_package / name))
            target = str(new_package / name)
            if digest != reference["prepared"]["copied"][name]["sha256"] or target in sources:
                raise ValueError("Archived dynamic pin differs from the private-copy pin")
            sources[target] = digest
        result[key] = sources
    return result


def build(
    *,
    host: str,
    hostname: str,
    physical_gpu: int,
    gpu_uuid: str,
    gpu_name: str,
    minimum_free_mib: int,
    must_exit_by_utc: str,
    fresh_inputs: dict[str, tuple[Path, str]] | None = None,
    run_root: Path | None = None,
) -> dict:
    if host not in ALLOWED_HOSTS or host == "143.248.201.66":
        raise ValueError("Exact nonexcluded host required")
    if not hostname or type(physical_gpu) is not int or physical_gpu < 0:
        raise ValueError("Observed hostname and physical GPU index required")
    if not gpu_uuid.startswith("GPU-") or not gpu_name:
        raise ValueError("Observed physical GPU identity required")
    expected_minimum = 37_000 if "A6000" in gpu_name else 23_000
    if minimum_free_mib != expected_minimum:
        raise ValueError("GPU-class-specific free-memory threshold required")
    deadline = datetime.fromisoformat(must_exit_by_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
        raise ValueError("Future timezone-aware exit deadline required")

    if run_root is not None and fresh_inputs is None:
        raise ValueError("Explicit fresh checkpoint inputs required for a run-bound declaration")
    base, digest = (
        (BASE_REFERENCE, BASE_REFERENCE_SHA256)
        if run_root is None
        else (V6_REFERENCE, V6_REFERENCE_SHA256)
    )
    if sha256(base) != digest:
        raise ValueError("Pinned initialization reference changed")
    result = copy.deepcopy(json.loads(base.read_text()))
    selected_inputs = DEFAULT_FRESH_INPUTS if fresh_inputs is None else fresh_inputs
    if set(selected_inputs) != {"prepared", "requirements", "consumption", "weights", "integrity"}:
        raise ValueError("Exact fresh private-copy input roles required")
    fresh = {}
    normalized_inputs = {}
    for role, (path, digest) in selected_inputs.items():
        path = path.resolve()
        if not path.is_relative_to(REPO) or len(digest) != 64:
            raise ValueError(f"Contained hash-pinned fresh input required: {role}")
        if sha256(path) != digest:
            raise ValueError(f"Pinned fresh private-copy input changed: {role}")
        fresh[role] = json.loads(path.read_text())
        normalized_inputs[role] = (path, digest)
    checkpoint = fresh["prepared"]["plan"]["checkpoint"]
    staging_root = fresh["prepared"]["plan"]["staging_root"]
    stage = Path(staging_root)
    integrity = fresh["integrity"]
    if (
        fresh["prepared"].get("valid") is not True
        or stage.parent != Path("/rhome/satyam/projects/georeuse-vla/runs")
        or Path(checkpoint).parent != stage
        or set(fresh["requirements"]) != {"model", "components"}
        or any(
            row["device"] != "cuda:0" for row in fresh["consumption"]["installed_weights"].values()
        )
        or integrity.get("schema") != "stage1-private-copy-integrity-audit-v1"
        or integrity.get("evidence_valid") is not True
        or integrity.get("prepared_sha256") != normalized_inputs["prepared"][1]
        or integrity.get("staging_root") != staging_root
        or integrity.get("checkpoint") != checkpoint
        or integrity.get("private_file_count") != len(fresh["prepared"]["copied"])
        or integrity.get("private_copy_bytes") != fresh["prepared"]["plan"]["copy_bytes"]
        or any(
            integrity.get(name) is not True
            for name in (
                "source_tree_full_hashes_valid",
                "source_regular_files_only",
                "source_unchanged_after_copy",
                "private_tree_full_hashes_valid",
                "private_regular_files_only",
                "private_link_count_one",
                "private_distinct_source_inodes",
                "stage_membership_exact",
                "private_copy_materialized",
            )
        )
    ):
        raise ValueError("Complete fresh GPU private-copy references required")
    result.update(
        {
            "prepared": fresh["prepared"],
            "loader_requirements": fresh["requirements"],
            "consumption_reference": fresh["consumption"],
            "weight_references": fresh["weights"],
            "private_copy_integrity": integrity,
            "checkpoint": checkpoint,
        }
    )
    result["input_pins"].update(
        {f"fresh_{role}": digest for role, (_, digest) in normalized_inputs.items()}
    )
    result.update(
        {
            "schema": "stage1-actual-policy-gpu-initialization-reference-v1",
            "declared_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "one original private-policy GPU initialization and zero inference",
            "device": "cuda:0",
            "initialize_calls": 1,
            "get_action_calls": 0,
            "inference_calls": 0,
            "maximum_runtime_seconds": 3_600,
            "must_exit_by_utc": deadline.isoformat(),
            "selected_host": host,
            "selected_hostname": hostname,
            "selected_physical_gpu": physical_gpu,
            "selected_gpu_uuid": gpu_uuid,
            "selected_gpu_name": gpu_name,
            "minimum_free_mib": minimum_free_mib,
            "maximum_utilization_percent": 5,
            "required_prelaunch_compute_pids": [],
            "libero_config": {
                "path": "/rhome/satyam/projects/georeuse-vla/.libero/config.yaml",
                "bytes": 617,
                "sha256": "7b8ce0e9a8a82948ffe6c25685dd3e06e31e21fadf237f78c2e526e87b1716bf",
            },
            "runner": {
                "path": str(REMOTE_REPO / "analysis" / RUNNER.name),
                "sha256": sha256(RUNNER),
            },
            "cpu_witness_helper": {
                "path": str(REMOTE_REPO / "analysis" / CPU_WITNESS_HELPER.name),
                "sha256": sha256(CPU_WITNESS_HELPER),
            },
            "launcher": {
                "path": str(REMOTE_REPO / "analysis" / LAUNCHER.name),
                "sha256": sha256(LAUNCHER),
            },
            "gpu_launch_authorized": False,
            "stage1_exit_certified": False,
        }
    )
    if run_root is not None:
        layout = str(REMOTE_REPO / LAYOUT_SOURCE)
        if result["expected_setup_sources"].get(layout) != V6_LAYOUT_SHA256:
            raise ValueError("Archived setup verifier pin differs")
        result["expected_setup_sources"][layout] = sha256(REPO / LAYOUT_SOURCE)
        result["input_pins"]["v6_gpu_reference"] = V6_REFERENCE_SHA256
        result = bind_run_cache_sources(result, run_root)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--hostname", required=True)
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--gpu-name", required=True)
    parser.add_argument("--minimum-free-mib", type=int, required=True)
    parser.add_argument("--must-exit-by-utc", required=True)
    parser.add_argument("--run-root", type=Path)
    for role in ("prepared", "requirements", "consumption", "weights", "integrity"):
        parser.add_argument(f"--{role}", type=Path)
        parser.add_argument(f"--{role}-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    explicit = {
        role: (getattr(args, role), getattr(args, f"{role}_sha256"))
        for role in ("prepared", "requirements", "consumption", "weights", "integrity")
    }
    supplied = [path is not None or digest is not None for path, digest in explicit.values()]
    if any(supplied) and not all(path is not None and digest is not None for path, digest in explicit.values()):
        raise ValueError("All explicit fresh private-copy paths and hashes are required")
    fresh_inputs = explicit if all(supplied) else None
    payload = (
        json.dumps(
            build(
                host=args.host,
                hostname=args.hostname,
                physical_gpu=args.physical_gpu,
                gpu_uuid=args.gpu_uuid,
                gpu_name=args.gpu_name,
                minimum_free_mib=args.minimum_free_mib,
                must_exit_by_utc=args.must_exit_by_utc,
                fresh_inputs=fresh_inputs,
                run_root=args.run_root,
            ),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    with args.output.open("x") as stream:
        stream.write(payload)
    print(
        json.dumps(
            {"path": str(args.output), "sha256": hashlib.sha256(payload.encode()).hexdigest()}
        )
    )


if __name__ == "__main__":
    main()
