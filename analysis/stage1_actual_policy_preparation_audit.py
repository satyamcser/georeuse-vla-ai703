"""Read-only pre-staging capacity and full source-tree audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import time
from pathlib import Path

from georeuse.experiments.baseline_checkpoint_layout import (
    checked_source_tree,
    checkpoint_plan,
)

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
PLAN = ROOT / "analysis/stage1_actual_policy_preparation_plan_20261012.json"
PLAN_SHA256 = "4cf5050bf4d301b197a4be48d5abefc1f069c6e65fd37bca6bf0048f9c452c06"
RESERVE_MULTIPLIER = 2
MIN_EXTRA_INODES = 100


def capacity_contract(plan, available_bytes, available_inodes):
    required_bytes = RESERVE_MULTIPLIER * plan["copy_bytes"]
    required_inodes = len(plan["active_files"]) + MIN_EXTRA_INODES
    if (
        type(available_bytes) is not int
        or available_bytes < required_bytes
        or type(available_inodes) is not int
        or available_inodes < required_inodes
    ):
        raise ValueError("Independent private-copy capacity/inode reserve failed")
    return {
        "available_bytes": available_bytes,
        "required_available_bytes": required_bytes,
        "available_inodes": available_inodes,
        "required_available_inodes": required_inodes,
        "capacity_valid": True,
    }


def probe(plan_path=PLAN, plan_sha256=PLAN_SHA256):
    if ROOT != REMOTE / "repo" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Contained remote CPU-only audit required")
    for name in ("TMPDIR", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME"):
        if not Path(os.environ.get(name, "/")).resolve().is_relative_to(REMOTE):
            raise ValueError("Contained audit cache paths required")
    raw = plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan_sha256:
        raise ValueError("Pinned preparation plan changed")
    plan = json.loads(raw)
    if (
        checkpoint_plan(plan["source"], plan["source_files"], plan["staging_root"], plan["root"])
        != plan
    ):
        raise ValueError("Preparation plan no longer round-trips")
    stage, source = Path(plan["staging_root"]), Path(plan["source"])
    if stage.exists() or stage.parent != REMOTE / "runs":
        raise ValueError("Exclusive absent direct staging root required")
    usage = shutil.disk_usage(stage.parent)
    fs = os.statvfs(stage.parent)
    capacity = capacity_contract(plan, usage.free, fs.f_favail)
    started = time.monotonic()
    identities = checked_source_tree(plan)
    elapsed = time.monotonic() - started
    if set(identities) != set(plan["source_files"]):
        raise ValueError("Full source identity denominator changed")
    for name in identities:
        mode = (source / name).stat().st_mode
        if not stat.S_ISREG(mode):
            raise ValueError("Every checkpoint source entry must be a regular file")
    if stage.exists():
        raise ValueError("Staging root appeared during read-only audit")
    return {
        "schema": "georeuse-private-preparation-readiness-v1",
        "scope": "read-only capacity/inode/full-source-pin pre-staging evidence",
        "evidence_valid": True,
        "plan_sha256": plan_sha256,
        "copy_bytes": plan["copy_bytes"],
        "source_file_count": len(identities),
        "source_tree_full_hashes_valid": True,
        "source_regular_files_only": True,
        "staging_root_absent_before_after": True,
        "pin_check_elapsed_seconds": elapsed,
        **capacity,
        "private_copy_materialized": False,
        "actual_policy_initialized": False,
        "gpu_used": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", default=PLAN_SHA256)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("New exclusive contained audit output required")
    plan = args.plan.resolve()
    if not plan.is_relative_to(ROOT / "analysis"):
        raise ValueError("Contained analysis plan required")
    record = probe(plan, args.plan_sha256)
    with output.open("x") as sink:
        json.dump(record, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
