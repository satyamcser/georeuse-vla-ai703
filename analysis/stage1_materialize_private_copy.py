"""Materialize one already-audited private checkpoint plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from georeuse.experiments.baseline_checkpoint_layout import materialize_checkpoint

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
REPO = ROOT / "repo"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--max-copy-bytes", type=int, required=True)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU-only preparation required")
    if not plan_path.is_relative_to(REPO / "analysis"):
        raise ValueError("Contained analysis plan required")
    raw = plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.plan_sha256:
        raise ValueError("Pinned preparation plan changed")
    plan = json.loads(raw)
    result = materialize_checkpoint(
        plan,
        enabled=True,
        max_copy_bytes=args.max_copy_bytes,
    )
    print(
        json.dumps(
            {
                "valid": result["valid"],
                "copied": len(result["copied"]),
                "elapsed_seconds": result["elapsed_seconds"],
                "status": str(Path(plan["staging_root"]) / "preparation-status.json"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
