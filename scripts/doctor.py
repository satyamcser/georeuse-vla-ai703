#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run(command: list[str], *, cwd: Path | None = None) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    return {
        "available": True,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def collect(workspace: Path | None = None) -> dict[str, Any]:
    tools = [
        "git",
        "conda",
        "micromamba",
        "uv",
        "cmake",
        "ninja",
        "nvidia-smi",
        "nsys",
        "ncu",
        "sbatch",
        "qsub",
        "bsub",
        "docker",
        "apptainer",
        "singularity",
        "rsync",
        "ssh",
    ]
    resolved_workspace = workspace.resolve() if workspace else Path.cwd().resolve()
    git_metadata = resolved_workspace / ".git"
    if shutil.which("git") and git_metadata.exists():
        git = run(["git", "status", "--short", "--branch"], cwd=resolved_workspace)
    else:
        git = {
            "available": False,
            "reason": "workspace is a source snapshot without Git metadata",
        }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "workspace": str(resolved_workspace),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
        },
        "cpu_count": os.cpu_count(),
        "tools": {name: shutil.which(name) for name in tools},
        "git": git,
        "gpu": run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ]
        ),
    }
    try:
        import torch

        manifest["torch"] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
        }
    except ImportError:
        manifest["torch"] = {"available": False}
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect a reproducible GeoReuse host manifest")
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    parser.add_argument(
        "--workspace",
        type=Path,
        help="workspace whose source-control state should be inspected",
    )
    args = parser.parse_args()

    manifest = collect(args.workspace)
    encoded = json.dumps(manifest, indent=2, sort_keys=True)
    print(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
