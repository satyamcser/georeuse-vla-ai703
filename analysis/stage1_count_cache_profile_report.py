#!/usr/bin/env python3
"""Compare the transport-plan count cache against the preceding profile."""

from __future__ import annotations

import json
from statistics import mean

from stage1_correspondence_optimized_profile_report import (
    REMOTE_ROOT,
    ROOT,
    metric_comparison,
    summarize_family,
)


def main() -> None:
    before = summarize_family(
        REMOTE_ROOT / "stage1-kv-dynamic-wrist-risk-mixed-profile-correspondence-optimized",
        "Correspondence optimized",
    )
    after_root = REMOTE_ROOT / "stage1-kv-dynamic-wrist-risk-mixed-profile-count-cache-optimized"
    if (after_root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("The count-cache profile did not exit successfully")
    after = summarize_family(after_root, "Count cache optimized")
    before_rows = before["episodes"]
    after_rows = after["episodes"]
    keys = [(row["seed"], row["task_id"]) for row in after_rows]
    if keys != [(seed, task) for seed in (7, 11, 13) for task in (0, 1, 2, 9)]:
        raise ValueError("Profile does not contain all 12 planned task/seed pairs")
    comparisons = {
        key: metric_comparison(before, after, key)
        for key in (
            "capture_frames_ms", "before_get_action_ms", "geometry_join_ms",
            "correspondence_ms", "kv_move_staging_ms", "wrist_risk_decision_ms",
            "model_action_ms",
        )
    }
    behavior_matches = all(
        all(old[key] == new[key] for key in (
            "seed", "task_id", "success", "reported_primary_reuse_pct",
            "reported_wrist_reuse_pct",
        ))
        for old, new in zip(before_rows, after_rows, strict=True)
    )
    payload = {
        "scope": {
            "date": "2026-10-02", "host": "143.248.201.62", "physical_gpu": 6,
            "suite": "LIBERO-Spatial", "tasks": [0, 1, 2, 9], "seeds": [7, 11, 13],
            "trials_per_task_seed": 1, "training": False,
            "shared_server": True, "exit_code": 0,
            "mode": "kv-transport-inline-filter-dynamic-wrist-risk",
            "selection_trace": "none", "geometry_trace": "none",
            "timing_trace": "summary", "kv_trace": "summary", "kv_start_layer": 2,
        },
        "before": before, "after": after, "comparisons": comparisons,
        "reported_behavior_matches": behavior_matches,
        "limitations": [
            "Separate runs on physical GPUs 7 (before) and 6 (after).",
            "Other users' workers remained resident on this shared host.",
            "Short profile; timing deltas do not isolate causality or establish final speedup.",
            "Behavior equality covers logged success and rounded reuse metrics, not action tensors.",
        ],
    }
    lines = [
        "# Stage 1 Count-Cache Profile", "", "Date: 2026-10-02", "",
        "LIBERO-Spatial tasks 0,1,2,9; seeds 7,11,13; one trial each. "
        "Non-training evaluation on 143.248.201.62, physical GPU 6.", "",
        "The change precomputes transport-plan action counts so summary properties "
        "do not repeatedly scan token decisions.", "",
        "| Metric | Correspondence optimized | Count cache optimized |",
        "|---|---:|---:|",
    ]
    for family in (before, after):
        family["steady_state_mean_step_ms"] = mean(
            row["average_step_ms"] for row in family["episodes"] if row["task_id"] != 0
        )
    old, new = before["aggregate"], after["aggregate"]
    lines.extend([
        f"| Success | {old['successes']}/{old['episodes']} | {new['successes']}/{new['episodes']} |",
        f"| Mean step ms | {old['mean_step_ms']:.2f} | {new['mean_step_ms']:.2f} |",
        f"| Mean step ms excluding task 0 | {before['steady_state_mean_step_ms']:.2f} | "
        f"{after['steady_state_mean_step_ms']:.2f} |",
        f"| Primary reuse | {old['mean_primary_reuse_pct']:.2f}% | {new['mean_primary_reuse_pct']:.2f}% |",
        f"| Wrist reuse | {old['mean_wrist_reuse_pct']:.2f}% | {new['mean_wrist_reuse_pct']:.2f}% |",
        f"| Timing records | {before['timing_trace']['record_count']} | {after['timing_trace']['record_count']} |",
        f"| KV transport records | {before['kv_trace']['record_count']} | {after['kv_trace']['record_count']} |",
        f"| Mean KV moves requested | {before['kv_trace']['mean_requested_move_count']:.2f} | "
        f"{after['kv_trace']['mean_requested_move_count']:.2f} |",
        f"| Mean KV moves applied | {before['kv_trace']['mean_applied_move_count']:.2f} | "
        f"{after['kv_trace']['mean_applied_move_count']:.2f} |", "",
        "| Timing bucket (ms/query) | Before | After | Change |", "|---|---:|---:|---:|",
    ])
    for key, row in comparisons.items():
        lines.append(
            f"| {key} | {row['before_mean_ms']:.3f} | {row['after_mean_ms']:.3f} | "
            f"{row['delta_pct']:+.1f}% |"
        )
    step_delta = new["mean_step_ms"] - old["mean_step_ms"]
    step_pct = 100 * step_delta / old["mean_step_ms"]
    payload["mean_step_delta_ms"] = step_delta
    payload["mean_step_delta_pct"] = step_pct
    lines.extend([
        "", f"Reported success/reuse metrics match: `{behavior_matches}`.", "",
        f"Measured mean step changed by {step_delta:+.2f} ms ({step_pct:+.1f}%). "
        "This profile does not demonstrate an overhead reduction or speedup. "
        "Both the geometry-join bucket and total step time increased. "
        "A controlled paired measurement is needed to distinguish a code regression "
        "from shared-host variability; this run alone cannot attribute the difference.", "",
    ])
    lines.extend(payload["limitations"])
    stem = ROOT / "analysis/stage1_count_cache_profile_20261002"
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": new, "reported_behavior_matches": behavior_matches}, indent=2))


if __name__ == "__main__":
    main()
