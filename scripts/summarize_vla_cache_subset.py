#!/usr/bin/env python3
"""Summarize GeoReuse Stage 0 OpenVLA-OFT/VLA-Cache subset runs."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


STEP_RE = re.compile(
    r"Average time per step:\s*([0-9.]+)\s*ms,\s*Control Frequency:\s*([0-9.]+)\s*Hz,"
    r"\s*Token Reusing Ratio \(Primary\):\s*([0-9.]+)\s*%,\s*,\s*Token Reusing Ratio \(Wrist\):\s*([0-9.]+)\s*%"
)


def _load_summary(run_dir: Path) -> dict:
    summaries = sorted((run_dir / "logs").glob("*summary.json"))
    if not summaries:
        raise FileNotFoundError(f"missing summary json under {run_dir / 'logs'}")
    return json.loads(summaries[-1].read_text(encoding="utf-8"))


def _load_step_metrics(run_dir: Path) -> dict[str, float | None]:
    stdout_path = run_dir / "stdout.log"
    if not stdout_path.exists():
        return {
            "average_time_per_step_ms": None,
            "control_frequency_hz": None,
            "primary_token_reuse_percent": None,
            "wrist_token_reuse_percent": None,
            "episode_step_metrics": [],
        }
    matches = STEP_RE.findall(stdout_path.read_text(encoding="utf-8", errors="replace"))
    if not matches:
        return {
            "average_time_per_step_ms": None,
            "control_frequency_hz": None,
            "primary_token_reuse_percent": None,
            "wrist_token_reuse_percent": None,
            "episode_step_metrics": [],
        }
    episode_metrics = [
        {
            "average_time_per_step_ms": float(avg_ms),
            "control_frequency_hz": float(hz),
            "primary_token_reuse_percent": float(primary),
            "wrist_token_reuse_percent": float(wrist),
        }
        for avg_ms, hz, primary, wrist in matches
    ]

    def mean(key: str) -> float:
        return sum(float(item[key]) for item in episode_metrics) / len(episode_metrics)

    return {
        "average_time_per_step_ms": mean("average_time_per_step_ms"),
        "control_frequency_hz": mean("control_frequency_hz"),
        "primary_token_reuse_percent": mean("primary_token_reuse_percent"),
        "wrist_token_reuse_percent": mean("wrist_token_reuse_percent"),
        "episode_step_metrics": episode_metrics,
    }


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: summarize_vla_cache_subset.py COMPARISON_ROOT", file=sys.stderr)
        return 2

    comparison_root = Path(sys.argv[1]).resolve()
    manifest_path = comparison_root / "paired_subset_manifest.jsonl"
    rows = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        run_dir = Path(item["run_dir"]).resolve()
        summary = _load_summary(run_dir)
        metrics = _load_step_metrics(run_dir)
        rows.append(
            {
                "mode": item["mode"],
                "seed": int(item["seed"]),
                "task_ids": summary["task_ids"],
                "num_trials_per_task": summary["num_trials_per_task"],
                "total_episodes": summary["total_episodes"],
                "total_successes": summary["total_successes"],
                "success_rate": summary["success_rate"],
                "run_dir": str(run_dir),
                **metrics,
            }
        )

    out_json = comparison_root / "paired_subset_summary.json"
    out_json.write_text(json.dumps({"runs": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    header = (
        "| mode | seed | tasks | episodes | successes | success_rate | mean_step_ms | mean_hz | "
        "mean_primary_reuse_% | mean_wrist_reuse_% |"
    )
    sep = "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            "| {mode} | {seed} | {tasks} | {episodes} | {successes} | {success_rate:.3f} | "
            "{avg_step_ms} | {hz} | {primary} | {wrist} |".format(
                mode=row["mode"],
                seed=row["seed"],
                tasks=",".join(str(task_id) for task_id in row["task_ids"]),
                episodes=row["total_episodes"],
                successes=row["total_successes"],
                success_rate=row["success_rate"],
                avg_step_ms="NA"
                if row["average_time_per_step_ms"] is None
                else f"{row['average_time_per_step_ms']:.4f}",
                hz="NA" if row["control_frequency_hz"] is None else f"{row['control_frequency_hz']:.2f}",
                primary="NA"
                if row["primary_token_reuse_percent"] is None
                else f"{row['primary_token_reuse_percent']:.2f}",
                wrist="NA"
                if row["wrist_token_reuse_percent"] is None
                else f"{row['wrist_token_reuse_percent']:.2f}",
            )
        )
    out_md = comparison_root / "paired_subset_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
