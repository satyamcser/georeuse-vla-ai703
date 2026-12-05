"""Materialize a new source reference with one exact timing-helper admission."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from analysis.stage1_runtime_timing_source_reconciliation import (
    add_to_expected_sources,
    reconcile,
)


ROOT = Path(__file__).resolve().parents[1]
BASE_CPU = ROOT / "analysis/stage1_actual_policy_cpu_initialization_reference_v5_20261019.json"
BASE_CPU_SHA256 = "23a6e913d5857bd440efb4b3b3c556bb49dd2596de91751e5d134956448acf29"
BASE_GPU = ROOT / "analysis/stage1_actual_policy_gpu_initialization_reference_20261019T0631Z.json"
BASE_GPU_SHA256 = "b918ef0217442976e0bed8d932fa4d14318d8141532ed7a7e54b12f2a83cb978"
HELPER = ROOT / "analysis/stage1_baseline_timing_report.py"
CONSUMERS = (
    ROOT / "baselines/vla_cache/run_libero_baseline_timing.py",
    ROOT / "georeuse/experiments/baseline_tokenizer_state.py",
)
CPU_OUTPUT = ROOT / "analysis/stage1_actual_policy_cpu_initialization_reference_v6_20261026.json"
GPU_OUTPUT = ROOT / "analysis/stage1_actual_policy_gpu_initialization_reference_20261026T0001Z.json"
EVIDENCE_OUTPUT = ROOT / "analysis/stage1_runtime_timing_source_reconciliation_20261026T0001Z.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, expected: str) -> dict:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Pinned base reference changed: {path} ({actual})")
    value = json.loads(path.read_text())
    if type(value) is not dict:
        raise ValueError("Pinned reference object required")
    return value


def materialize() -> tuple[dict, dict, dict]:
    cpu = load(BASE_CPU, BASE_CPU_SHA256)
    gpu = load(BASE_GPU, BASE_GPU_SHA256)
    if (
        len(cpu["runtime_sources"]) != 41
        or len(cpu["expected_sources"]) != 53
        or cpu["runtime_sources"] != gpu["runtime_sources"]
        or cpu["expected_sources"] != gpu["expected_sources"]
    ):
        raise ValueError("Exact 41/53 reconciled base denominators required")
    pin = reconcile(helper=HELPER, consumers=CONSUMERS)
    repaired_cpu = copy.deepcopy(cpu)
    repaired_gpu = copy.deepcopy(gpu)
    for result in (repaired_cpu, repaired_gpu):
        result["expected_sources"] = add_to_expected_sources(result["expected_sources"], pin)
        result["timing_helper_reconciliation"] = {
            "scope": "exact imports from baseline timing and tokenizer consumers",
            "source_pins": pin,
            "consumer_paths": [
                "/rhome/satyam/projects/georeuse-vla/repo/baselines/vla_cache/run_libero_baseline_timing.py",
                "/rhome/satyam/projects/georeuse-vla/repo/georeuse/experiments/baseline_tokenizer_state.py",
            ],
            "broad_manifest_union_used": False,
            "candidate_runtime_state_used": False,
            "stage1_exit_certified": False,
        }
        result["input_pins"] = dict(result["input_pins"])
        result["input_pins"]["timing_helper"] = sha256(HELPER)
        result["gpu_launch_authorized"] = False
        result["stage1_exit_certified"] = False
    if len(repaired_cpu["expected_sources"]) != 54:
        raise ValueError("Exact one-source expected denominator required")
    evidence = {
        "schema": "stage1-runtime-timing-source-reconciliation-v1",
        "base_cpu_reference_sha256": BASE_CPU_SHA256,
        "base_gpu_reference_sha256": BASE_GPU_SHA256,
        "timing_helper_source_sha256": sha256(HELPER),
        "runtime_source_count_unchanged": 41,
        "expected_source_count_before": 53,
        "expected_source_count_after": 54,
        "added_sources": pin,
        "consumer_paths": repaired_cpu["timing_helper_reconciliation"]["consumer_paths"],
        "broad_manifest_union_used": False,
        "candidate_runtime_state_used": False,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
    }
    return repaired_cpu, repaired_gpu, evidence


def write_new(path: Path, value: dict) -> str:
    if path.exists():
        raise FileExistsError(path)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(payload)
    return hashlib.sha256(payload.encode()).hexdigest()


def main() -> None:
    cpu, gpu, evidence = materialize()
    cpu_sha = write_new(CPU_OUTPUT, cpu)
    gpu_sha = write_new(GPU_OUTPUT, gpu)
    evidence["output_cpu_reference_sha256"] = cpu_sha
    evidence["output_gpu_reference_sha256"] = gpu_sha
    evidence_sha = write_new(EVIDENCE_OUTPUT, evidence)
    print(json.dumps({"cpu": cpu_sha, "gpu": gpu_sha, "evidence": evidence_sha}))


if __name__ == "__main__":
    main()
