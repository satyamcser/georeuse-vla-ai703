"""Independently revalidate one materialized Stage 1 private checkpoint copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

from baselines.vla_cache.run_libero_private_baseline import checked_prepared

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
REPO = ROOT / "repo"
MAX_JSON_BYTES = 32 * 1024 * 1024


def checked_json(path: Path, expected_sha256: str) -> dict:
    path = path.resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError("Contained regular JSON input required")
    before = path.stat()
    if before.st_size > MAX_JSON_BYTES or not stat.S_ISREG(before.st_mode):
        raise ValueError("Bounded regular JSON input required")
    payload = path.read_bytes()
    after = path.stat()
    identity = lambda row: (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)
    if hashlib.sha256(payload).hexdigest() != expected_sha256 or identity(before) != identity(after):
        raise ValueError("Pinned JSON input changed while reading")
    return json.loads(payload)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(prepared: dict, prepared_sha256: str, output: Path) -> dict:
    checked_prepared(prepared, output.parent / f"{output.stem}-evidence-root")
    plan = prepared["plan"]
    source = Path(plan["source"])
    checkpoint = Path(plan["checkpoint"])
    stage = Path(plan["staging_root"])
    expected = plan["active_files"]

    destination_bytes = 0
    for name, pin in expected.items():
        original = source / name
        target = checkpoint / name
        original_stat = original.stat()
        target_stat = target.stat()
        if not stat.S_ISREG(original_stat.st_mode) or not stat.S_ISREG(target_stat.st_mode):
            raise ValueError("Source and private-copy entries must be regular files")
        if target_stat.st_nlink != 1:
            raise ValueError("Every private-copy entry must have link count one")
        if (target_stat.st_dev, target_stat.st_ino) == (
            original_stat.st_dev,
            original_stat.st_ino,
        ):
            raise ValueError("Private-copy entry shares the source inode")
        if target_stat.st_size != pin["bytes"] or file_sha256(target) != pin["sha256"]:
            raise ValueError("Private-copy bytes changed after materialization")
        destination_bytes += target_stat.st_size

    stage_files = {
        str(path.relative_to(stage))
        for path in stage.rglob("*")
        if path.is_file()
    }
    expected_stage_files = {
        "preparation-intent.json",
        "preparation-status.json",
        *(str(Path(source.name) / name) for name in expected),
    }
    if stage_files != expected_stage_files or any(path.is_symlink() for path in stage.rglob("*")):
        raise ValueError("Private staging membership or symlink state changed")

    return {
        "schema": "stage1-private-copy-integrity-audit-v1",
        "scope": "full source/destination bytes, membership, regular-file, link and inode audit",
        "evidence_valid": True,
        "prepared_sha256": prepared_sha256,
        "staging_root": str(stage),
        "checkpoint": str(checkpoint),
        "source_file_count": len(plan["source_files"]),
        "private_file_count": len(expected),
        "private_copy_bytes": destination_bytes,
        "source_tree_full_hashes_valid": True,
        "source_regular_files_only": True,
        "source_unchanged_after_copy": True,
        "private_tree_full_hashes_valid": True,
        "private_regular_files_only": True,
        "private_link_count_one": True,
        "private_distinct_source_inodes": True,
        "stage_membership_exact": True,
        "private_copy_materialized": True,
        "actual_policy_initialized": False,
        "gpu_used": False,
        "launch_ready": False,
        "stage1_exit_certified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU-only private-copy audit required")
    for name in ("TMPDIR", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME"):
        if not Path(os.environ.get(name, "/")).resolve().is_relative_to(ROOT):
            raise ValueError("Contained cache paths required")
    output = args.output.resolve()
    if not output.is_relative_to(REPO / "analysis") or output.exists():
        raise ValueError("New exclusive contained audit output required")
    prepared = checked_json(args.prepared, args.prepared_sha256)
    result = audit(prepared, args.prepared_sha256, output)
    with output.open("x") as sink:
        json.dump(result, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
