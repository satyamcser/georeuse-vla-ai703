"""Bind the corrected source reference to a new audited private-copy input set."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis/stage1_actual_policy_gpu_initialization_reference_20261019T0631Z.json"
BASE_SHA = "b918ef0217442976e0bed8d932fa4d14318d8141532ed7a7e54b12f2a83cb978"
CPU = ROOT / "analysis/stage1_actual_policy_cpu_initialization_reference_v5_20261019.json"
CPU_SHA = "23a6e913d5857bd440efb4b3b3c556bb49dd2596de91751e5d134956448acf29"
OUTPUT = ROOT / "analysis/stage1_actual_policy_gpu_initialization_reference_20261019T0635Z.json"

FRESH = {
    "prepared": (ROOT / "artifacts/remote/stage1-actual-policy-private-20261019T0631Z/preparation-status.json", "6b8ef24099079ef32d60dc1ec8afb5e0754e794df0c0e3302c28b20ba3d2df1e"),
    "requirements": (ROOT / "analysis/stage1_actual_policy_loader_requirements_20261019T0631Z.json", "c7901635b631a1ac61767eb1a973546225cbc7a293268c6043ace9981c1cd452"),
    "consumption": (ROOT / "analysis/stage1_actual_policy_consumption_reference_20261019T0631Z.json", "38833a7b43fd687f5724585bb4a10b2550f8265bf0da3d15b775f167a5dccadd"),
    "weights": (ROOT / "analysis/stage1_actual_policy_weight_references_20261014T1220Z.json", "9a23d33053349037c9f65f86bcd5ee57d97c06ffda74c2af156d9d54520d3b0e"),
    "integrity": (ROOT / "analysis/stage1_private_copy_integrity_20261019T0631Z.json", "2ad7b919b5a7bc9963f6ac8ef6fdf96f7f739d2edc0a87640d9ca2b3c63332b9")
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, digest: str) -> dict:
    if sha256(path) != digest:
        raise ValueError(f"Pinned input changed: {path}")
    return json.loads(path.read_text())


def main() -> None:
    base = load(BASE, BASE_SHA)
    cpu = load(CPU, CPU_SHA)
    if len(cpu["runtime_sources"]) != 41 or len(cpu["expected_sources"]) != 53:
        raise ValueError("Corrected v5 source reference required")
    fresh = {role: load(path, digest) for role, (path, digest) in FRESH.items()}
    prepared = fresh["prepared"]
    integrity = fresh["integrity"]
    checkpoint = prepared["plan"]["checkpoint"]
    staging_root = prepared["plan"]["staging_root"]
    if (
        prepared.get("valid") is not True
        or integrity.get("evidence_valid") is not True
        or integrity.get("staging_root") != staging_root
        or integrity.get("checkpoint") != checkpoint
        or integrity.get("private_file_count") != len(prepared["copied"])
        or integrity.get("private_copy_bytes") != prepared["plan"]["copy_bytes"]
    ):
        raise ValueError("Complete fresh private-copy evidence required")
    result = copy.deepcopy(base)
    result.update(
        {
            "prepared": prepared,
            "loader_requirements": fresh["requirements"],
            "consumption_reference": fresh["consumption"],
            "weight_references": fresh["weights"],
            "private_copy_integrity": integrity,
            "checkpoint": checkpoint,
            "runtime_sources": cpu["runtime_sources"],
            "expected_sources": cpu["expected_sources"],
            "runtime_source_delta": cpu["runtime_source_delta"],
            "declared_at_utc": "2026-10-19T06:35:00+00:00",
            "must_exit_by_utc": "2026-10-19T08:45:00+00:00",
            "gpu_launch_authorized": False,
            "stage1_exit_certified": False
        }
    )
    result["input_pins"] = dict(result["input_pins"])
    result["input_pins"].update({f"fresh_{role}": digest for role, (_, digest) in FRESH.items()})
    result["input_pins"]["corrected_cpu_reference"] = CPU_SHA
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    OUTPUT.write_text(payload)
    print(json.dumps({"path": str(OUTPUT), "sha256": sha256(OUTPUT)}))


if __name__ == "__main__":
    main()
