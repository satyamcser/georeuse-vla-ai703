"""Apply only the exact observed runtime-source delta to new references."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_CPU = ROOT / "analysis/stage1_actual_policy_cpu_initialization_reference_v4_20261017.json"
BASE_CPU_SHA256 = "52eeec23c72edadaf095d09b10e277703b4103d2401830b2b0af7e45415b6ac4"
BASE_GPU = ROOT / "analysis/stage1_actual_policy_gpu_initialization_reference_20261019T0640Z.json"
BASE_GPU_SHA256 = "dfabaa99c08b01f646e108577e83203c19b8a5b2fb09bc306715fbb7d29a8705"
DELTA = ROOT / "analysis/stage1_actual_policy_runtime_source_delta_20261019T0631Z.json"
CPU_OUTPUT = ROOT / "analysis/stage1_actual_policy_cpu_initialization_reference_v5_20261019.json"
GPU_OUTPUT = ROOT / "analysis/stage1_actual_policy_gpu_initialization_reference_20261019T0631Z.json"
EVIDENCE_OUTPUT = ROOT / "analysis/stage1_runtime_source_reconciliation_20261019T0631Z.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, digest: str) -> dict:
    if sha256(path) != digest:
        raise ValueError(f"Pinned reference changed: {path}")
    value = json.loads(path.read_text())
    if type(value) is not dict:
        raise ValueError("Pinned JSON object required")
    return value


def main() -> None:
    delta = load(DELTA, sha256(DELTA))
    if delta["schema"] != "stage1-runtime-source-delta-v1":
        raise ValueError("Exact runtime delta required")
    added = delta["added_sources"]
    if len(added) != 4 or delta["base_runtime_source_count"] != 37:
        raise ValueError("Unexpected runtime delta denominator")

    cpu = load(BASE_CPU, BASE_CPU_SHA256)
    if len(cpu["runtime_sources"]) != 37 or len(cpu["expected_sources"]) != 49:
        raise ValueError("Expected v4 source denominators required")
    if set(added) & (set(cpu["runtime_sources"]) | set(cpu["expected_sources"])):
        raise ValueError("Runtime delta overlaps existing reference")

    repaired_cpu = copy.deepcopy(cpu)
    repaired_cpu["runtime_sources"].update(added)
    repaired_cpu["expected_sources"].update(added)
    repaired_cpu["runtime_source_delta"] = delta
    repaired_cpu["runtime_sources"] = dict(sorted(repaired_cpu["runtime_sources"].items()))
    repaired_cpu["expected_sources"] = dict(sorted(repaired_cpu["expected_sources"].items()))
    if len(repaired_cpu["runtime_sources"]) != 41 or len(repaired_cpu["expected_sources"]) != 53:
        raise ValueError("Reconciled source denominators are incorrect")

    gpu = load(BASE_GPU, BASE_GPU_SHA256)
    if gpu["runtime_sources"] != cpu["runtime_sources"] or gpu["expected_sources"] != cpu["expected_sources"]:
        raise ValueError("GPU and CPU base references differ")
    repaired_gpu = copy.deepcopy(gpu)
    repaired_gpu["runtime_sources"] = repaired_cpu["runtime_sources"]
    repaired_gpu["expected_sources"] = repaired_cpu["expected_sources"]
    repaired_gpu["runtime_source_delta"] = delta
    repaired_gpu["input_pins"] = dict(repaired_gpu["input_pins"])
    repaired_gpu["input_pins"]["runtime_source_delta"] = sha256(DELTA)
    repaired_gpu["declared_at_utc"] = "2026-10-19T06:31:00+00:00"
    repaired_gpu["gpu_launch_authorized"] = False
    repaired_gpu["stage1_exit_certified"] = False

    evidence = {
        "schema": "stage1-runtime-source-reconciliation-v1",
        "scope": "exact four-source live delta plus pinned Transformers generated-class construction",
        "base_cpu_reference_sha256": BASE_CPU_SHA256,
        "base_gpu_reference_sha256": BASE_GPU_SHA256,
        "delta_sha256": sha256(DELTA),
        "runtime_source_count_before": 37,
        "runtime_source_count_after": 41,
        "expected_source_count_before": 49,
        "expected_source_count_after": 53,
        "only_exact_observed_delta_added": True,
        "broad_manifest_union_used": False,
        "candidate_runtime_state_used": False,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False
    }
    outputs = ((CPU_OUTPUT, repaired_cpu), (GPU_OUTPUT, repaired_gpu))
    for path, value in outputs:
        if path.exists():
            raise FileExistsError(path)
        payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        path.write_text(payload)
        print(json.dumps({"path": str(path), "sha256": sha256(path)}))
    evidence["output_cpu_reference_sha256"] = sha256(CPU_OUTPUT)
    evidence["output_gpu_reference_sha256"] = sha256(GPU_OUTPUT)
    payload = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    EVIDENCE_OUTPUT.write_text(payload)
    print(json.dumps({"path": str(EVIDENCE_OUTPUT), "sha256": sha256(EVIDENCE_OUTPUT)}))


if __name__ == "__main__":
    main()
