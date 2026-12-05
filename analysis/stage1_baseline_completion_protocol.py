"""Emit a non-executable baseline coverage proposal, never a launch authorization."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TASKS = tuple(range(10))
SEEDS = (7, 11, 13)
INITIAL_STATE_INDICES = tuple(range(5))


def coverage_proposal():
    cases = []
    for seed in SEEDS:
        labels = (
            ("cache", "full-inference") if seed == 11 else ("full-inference", "cache")
        )
        for label in labels:
            cases.append(
                {
                    "case_id": f"case-{len(cases):02d}-{label}-seed-{seed}",
                    "label": label,
                    "seed": seed,
                    "task_ids": list(TASKS),
                    "initial_state_indices": list(INITIAL_STATE_INDICES),
                    "num_trials_per_task": len(INITIAL_STATE_INDICES),
                    "use_vla_cache": label == "cache",
                    "temporal_frame_protocol": "faithful-upstream",
                    "georeuse_cache_mode": "off",
                    "episode_records": len(TASKS) * len(INITIAL_STATE_INDICES),
                }
            )
    return {
        "status": "proposal_not_launchable",
        "scope": "engineering_coverage_only_not_formal_reproduction",
        "stage1_exit_certified": False,
        "launch_ready": False,
        "formal_reference_target": None,
        "formal_reproduction_tolerance": None,
        "expected_duration_seconds": None,
        "cases": cases,
        "episode_records_total": sum(case["episode_records"] for case in cases),
        "episode_records_per_mode": len(TASKS)
        * len(INITIAL_STATE_INDICES)
        * len(SEEDS),
        "unique_task_initial_state_indices_per_mode": len(TASKS)
        * len(INITIAL_STATE_INDICES),
        "matched_task_state_seed_cells": len(TASKS)
        * len(INITIAL_STATE_INDICES)
        * len(SEEDS),
        "dependence_warning": "Seed repeats share the same task/initial-state index; do not count them as new initial states",
        "launch_blockers": [
            "Formal reference and tolerance unresolved; engineering coverage cannot certify original Stage 1",
            "Existing paired timing runner rejects no-cache and trials != 1; separate CPU-validated integration required",
            "Five distinct initial-state indices per task must be present and content-pinned before any launch",
            "Expected duration and task timeout envelope not validated; never split a >1h job merely to evade approval",
            "Fresh seven-host inventory, immediate UUID/idle guards and deadline fit required at launch time",
        ],
        "quality_reporting": {
            "primary_unit": "task/initial-state index, with seed repeats kept in that cluster",
            "all_failures_retained": True,
            "pool_historical_pilot": False,
            "report_per_task_state_seed": True,
            "parity_claim_allowed": False,
        },
        "timing_reporting": {
            "scope": "CUDA-synchronized full get_action wall time; record I/O excluded",
            "percentiles": [50, 95, 99],
            "warmup_rule": "Keep all queries; exclude first 3 process queries and first 2 queries per task from warmed distribution",
            "pair_unit": "task/state/seed",
            "physical_gpu": "same UUID, sequential conditions",
            "threshold_for_success": None,
            "timing_is_not_control_step_or_full_episode_latency": True,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proposal = coverage_proposal()
    proposal["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    inputs = (
        "GeoReuse-VLA_Final_Research_Specification.md",
        "analysis/stage1_baseline_acceptance_audit_validated_20261010.json",
        "baselines/vla_cache/run_libero_paired_profile.py",
        "artifacts/remote/pinned_run_libero_eval_temporal_audit_20261003.py",
    )
    proposal["basis_sha256"] = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in inputs
    }
    with args.output.open("x") as sink:
        json.dump(proposal, sink, indent=2, sort_keys=True)
        sink.write("\n")
    print(
        json.dumps(
            {
                key: proposal[key]
                for key in (
                    "status",
                    "episode_records_total",
                    "launch_ready",
                    "stage1_exit_certified",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
