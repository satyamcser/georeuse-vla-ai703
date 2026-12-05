"""Record private-checkpoint setup effects after a preserved initialization failure."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from georeuse.experiments.baseline_checkpoint_layout import setup_effect_report

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
PREPARED = (
    ROOT
    / "runs/stage1-actual-policy-private-20261013T0810KST/preparation-status.json"
)
PREPARED_SHA256 = "5e534f1961018ac9b9fdb9cabffa98adcc377aaf0d04cdaadfb5429522dfc702"
UPSTREAM = (
    ROOT
    / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b"
    / "src/openvla-oft/prismatic/extern/hf"
)
MODEL_SOURCES = {
    "configuration_prismatic.py": {
        "path": str(UPSTREAM / "configuration_prismatic.py"),
        "sha256": "68cc5ae34f1b46af3168d8d479cb81bb776965653453fd904aa8eefb6c8f9f68",
        "bytes": 5865,
    },
    "modeling_prismatic.py": {
        "path": str(UPSTREAM / "modeling_prismatic.py"),
        "sha256": "58011d78a27a1b44a8729052b5fd8e06c4dec79fe531e3c91ef91538ccdc1e3a",
        "bytes": 49212,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failed-witness", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT):
        raise ValueError("Unique contained output required")
    if hashlib.sha256(PREPARED.read_bytes()).hexdigest() != PREPARED_SHA256:
        raise ValueError("Prepared private-copy status changed")
    witness = args.failed_witness.resolve()
    if not witness.is_relative_to(ROOT / "runs") or not witness.is_file():
        raise ValueError("Contained preserved failed witness required")
    failed = json.loads(witness.read_text())
    if (
        failed.get("evidence_valid") is not False
        or failed.get("raised_type") != "UnpicklingError"
        or failed.get("initialize_returned") is not False
    ):
        raise ValueError("Expected preserved original CPU initialization failure")
    prepared = json.loads(PREPARED.read_text())
    effects = setup_effect_report(prepared, MODEL_SOURCES, enabled=True)
    result = {
        "schema": "stage1-actual-policy-post-failure-file-effects-v1",
        "scope": "complete private/source file effects after failed original CPU initialization",
        "failed_witness": str(witness),
        "failed_witness_sha256": hashlib.sha256(witness.read_bytes()).hexdigest(),
        "effects": effects,
        "evidence_valid": effects.get("valid") is True,
        "loader_event_counts_recovered": False,
        "inference_calls": 0,
        "get_action_calls": 0,
        "gpu_used": False,
        "stage1_exit_certified": False,
    }
    with args.output.open("x") as sink:
        json.dump(result, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "evidence_valid": result["evidence_valid"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
