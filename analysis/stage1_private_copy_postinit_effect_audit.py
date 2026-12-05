"""Record complete source/private checkpoint effects after one initialization."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
REPO = ROOT / "repo"
MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_EXTRA_HASH_BYTES = 256 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_json(path: Path, expected: str) -> dict:
    path = path.resolve()
    before = path.stat()
    if (
        not path.is_relative_to(ROOT)
        or not stat.S_ISREG(before.st_mode)
        or before.st_size > MAX_JSON_BYTES
    ):
        raise ValueError("Contained bounded regular JSON input required")
    payload = path.read_bytes()
    after = path.stat()
    identity = lambda row: (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)
    if identity(before) != identity(after) or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Pinned JSON input changed while reading")
    value = json.loads(payload)
    if type(value) is not dict:
        raise ValueError("Pinned JSON object required")
    return value


def files(root: Path) -> tuple[dict[str, Path], list[str]]:
    paths = list(root.rglob("*"))
    return (
        {str(path.relative_to(root)): path for path in paths if path.is_file()},
        sorted(str(path.relative_to(root)) for path in paths if path.is_symlink()),
    )


def expected_rows(root: Path, expected: dict, source: Path | None = None) -> dict:
    rows = {}
    for name, pin in sorted(expected.items()):
        path = root / name
        row = {
            "present": path.is_file(),
            "regular": False,
            "bytes_expected": pin["bytes"],
            "bytes_actual": None,
            "sha256_expected": pin["sha256"],
            "sha256_actual": None,
        }
        if path.is_file():
            current = path.stat()
            row.update(
                {
                    "regular": stat.S_ISREG(current.st_mode),
                    "bytes_actual": current.st_size,
                    "sha256_actual": sha256(path),
                    "nlink": current.st_nlink,
                }
            )
            if source is not None and (source / name).exists():
                original = (source / name).stat()
                row["distinct_source_inode"] = (current.st_dev, current.st_ino) != (
                    original.st_dev,
                    original.st_ino,
                )
        row["matched"] = (
            row["present"]
            and row["regular"]
            and row["bytes_actual"] == row["bytes_expected"]
            and row["sha256_actual"] == row["sha256_expected"]
            and (source is None or (row.get("nlink") == 1 and row["distinct_source_inode"]))
        )
        rows[name] = row
    return rows


def extra_rows(actual: dict[str, Path], expected: set[str]) -> list[dict]:
    rows = []
    for name in sorted(actual.keys() - expected):
        path = actual[name]
        current = path.stat()
        rows.append(
            {
                "path": name,
                "bytes": current.st_size,
                "mode": oct(stat.S_IMODE(current.st_mode)),
                "nlink": current.st_nlink,
                "sha256": sha256(path)
                if stat.S_ISREG(current.st_mode) and current.st_size <= MAX_EXTRA_HASH_BYTES
                else None,
            }
        )
    return rows


def audit(prepared: dict, prepared_sha256: str) -> dict:
    if prepared.get("valid") is not True or type(prepared.get("plan")) is not dict:
        raise ValueError("Valid pinned preparation record required")
    plan = prepared["plan"]
    source = Path(plan["source"])
    checkpoint = Path(plan["checkpoint"])
    stage = Path(plan["staging_root"])
    if not all(path.resolve().is_relative_to(ROOT) for path in (source, checkpoint, stage)):
        raise ValueError("Contained source and staging paths required")
    source_actual, source_symlinks = files(source)
    private_actual, private_symlinks = files(checkpoint)
    stage_actual, stage_symlinks = files(stage)
    source_expected = plan["source_files"]
    private_expected = plan["active_files"]
    source_rows = expected_rows(source, source_expected)
    private_rows = expected_rows(checkpoint, private_expected, source)
    expected_stage = {
        "preparation-intent.json",
        "preparation-status.json",
        *(str(Path(source.name) / name) for name in private_expected),
    }
    source_valid = (
        not source_symlinks
        and set(source_actual) == set(source_expected)
        and all(row["matched"] for row in source_rows.values())
    )
    private_valid = (
        not private_symlinks
        and set(private_actual) == set(private_expected)
        and all(row["matched"] for row in private_rows.values())
    )
    stage_valid = not stage_symlinks and set(stage_actual) == expected_stage
    valid = source_valid and private_valid and stage_valid
    return {
        "schema": "stage1-private-copy-postinit-effect-audit-v1",
        "scope": "complete post-initialization source/private bytes and membership",
        "prepared_sha256": prepared_sha256,
        "source": str(source),
        "checkpoint": str(checkpoint),
        "staging_root": str(stage),
        "source_expected_count": len(source_expected),
        "source_actual_count": len(source_actual),
        "source_missing": sorted(set(source_expected) - source_actual.keys()),
        "source_extra": extra_rows(source_actual, set(source_expected)),
        "source_symlinks": source_symlinks,
        "source_mismatches": {
            name: row for name, row in source_rows.items() if not row["matched"]
        },
        "source_unchanged": source_valid,
        "private_expected_count": len(private_expected),
        "private_actual_count": len(private_actual),
        "private_missing": sorted(set(private_expected) - private_actual.keys()),
        "private_extra": extra_rows(private_actual, set(private_expected)),
        "private_symlinks": private_symlinks,
        "private_mismatches": {
            name: row for name, row in private_rows.items() if not row["matched"]
        },
        "private_expected_files_unchanged": all(
            row["matched"] for row in private_rows.values()
        ),
        "private_membership_unchanged": set(private_actual) == set(private_expected),
        "stage_actual_count": len(stage_actual),
        "stage_expected_count": len(expected_stage),
        "stage_missing": sorted(expected_stage - stage_actual.keys()),
        "stage_extra": extra_rows(stage_actual, expected_stage),
        "stage_symlinks": stage_symlinks,
        "stage_membership_unchanged": stage_valid,
        "actual_policy_initialized": True,
        "gpu_used": True,
        "evidence_valid": valid,
        "private_copy_reusable": valid,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU-only post-initialization effect audit required")
    for name in ("TMPDIR", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME"):
        if not Path(os.environ.get(name, "/")).resolve().is_relative_to(ROOT):
            raise ValueError("Contained cache paths required")
    output = args.output.resolve()
    if not output.is_relative_to(REPO / "analysis") or output.exists():
        raise ValueError("New exclusive contained audit output required")
    prepared = checked_json(args.prepared, args.prepared_sha256)
    result = audit(prepared, args.prepared_sha256)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "evidence_valid": result["evidence_valid"]}))


if __name__ == "__main__":
    main()
