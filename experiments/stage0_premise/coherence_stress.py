#!/usr/bin/env python
"""Run the Stage 0 synthetic physical-coherence stress experiment."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from georeuse.experiments.stage0_coherence import CoherenceStressConfig, run_coherence_stress


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Root directory for run outputs",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional deterministic run id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_coherence_stress(
        CoherenceStressConfig(),
        run_root=args.run_root,
        run_id=args.run_id,
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
