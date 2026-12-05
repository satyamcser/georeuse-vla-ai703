#!/usr/bin/env python3
"""Generate the Stage 1 batched-capture profile report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = ROOT / "artifacts/remote"
BEFORE_ROOT = REMOTE_ROOT / "stage1-kv-dynamic-wrist-risk-mixed-profile-timing"
AFTER_ROOT = REMOTE_ROOT / "stage1-kv-dynamic-wrist-risk-mixed-profile-batched-capture"
MODE = "kv-transport-inline-filter-dynamic-wrist-risk"
REPORT_MD = ROOT / "analysis/stage1_batched_capture_profile_20261001.md"
REPORT_JSON = ROOT / "analysis/stage1_batched_capture_profile_20261001.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_batched_capture_profile_20261001.svg"

TASK_IDS = [0, 1, 2, 9]
METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)
SUCCESS_RE = re.compile(r"Success:\s+(?P<success>True|False)")


def avg(values: list[float]) -> float:
    return mean(values) if values else 0.0


def std(values: list[float]) -> float:
    return pstdev(values) if values else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def seed_from_run_dir(run_dir: Path) -> int:
    match = re.search(r"seed-(\d+)", run_dir.name)
    if not match:
        raise ValueError(f"Could not parse seed from {run_dir}")
    return int(match.group(1))


def run_dirs(root: Path) -> list[Path]:
    mode_root = root / MODE
    runs = sorted(path for path in mode_root.iterdir() if path.is_dir())
    if len(runs) != 3:
        raise ValueError(f"Expected 3 run dirs in {mode_root}, found {len(runs)}")
    return runs


def parse_stdout(run_dir: Path) -> list[dict[str, Any]]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    metrics = list(METRIC_RE.finditer(text))
    successes = list(SUCCESS_RE.finditer(text))
    if len(metrics) != len(TASK_IDS) or len(successes) != len(TASK_IDS):
        raise ValueError(f"Unexpected stdout row count in {run_dir}")
    seed = seed_from_run_dir(run_dir)
    return [
        {
            "seed": seed,
            "task_id": task_id,
            "success": success.group("success") == "True",
            "average_step_ms": float(metric.group("step_ms")),
            "control_frequency_hz": float(metric.group("hz")),
            "reported_primary_reuse_pct": float(metric.group("primary")),
            "reported_wrist_reuse_pct": float(metric.group("wrist")),
        }
        for task_id, metric, success in zip(TASK_IDS, metrics, successes, strict=True)
    ]


def summarize_family(root: Path, label: str) -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []
    kv_records: list[dict[str, Any]] = []
    for run_dir in run_dirs(root):
        seed = seed_from_run_dir(run_dir)
        episodes.extend(parse_stdout(run_dir))
        for record in load_jsonl(run_dir / "vla_cache_geometry_timing_trace.jsonl"):
            record["seed"] = seed
            timing_records.append(record)
        for record in load_jsonl(run_dir / "vla_cache_kv_transport_trace.jsonl"):
            record["seed"] = seed
            kv_records.append(record)

    timing_keys = sorted({key for row in timing_records for key in row.get("timing_ms", {})})
    timing = {}
    for key in timing_keys:
        values = [float(row.get("timing_ms", {}).get(key, 0.0)) for row in timing_records]
        nonzero = [value for value in values if value]
        timing[key] = {
            "mean_all_ms": avg(values),
            "mean_nonzero_ms": avg(nonzero),
            "nonzero_records": len(nonzero),
        }
    count_keys = sorted({key for row in timing_records for key in row.get("counts", {})})
    counts = {
        key: sum(int(row.get("counts", {}).get(key, 0)) for row in timing_records)
        for key in count_keys
    }
    step_values = [float(row["average_step_ms"]) for row in episodes]
    kv_summaries = [row["transport_summary"] for row in kv_records if "transport_summary" in row]
    return {
        "label": label,
        "root": str(root),
        "episodes": sorted(episodes, key=lambda row: (row["seed"], row["task_id"])),
        "aggregate": {
            "successes": sum(1 for row in episodes if row["success"]),
            "episodes": len(episodes),
            "success_rate": sum(1 for row in episodes if row["success"]) / len(episodes),
            "mean_step_ms": avg(step_values),
            "std_step_ms": std(step_values),
            "mean_primary_reuse_pct": avg(
                [float(row["reported_primary_reuse_pct"]) for row in episodes]
            ),
            "mean_wrist_reuse_pct": avg(
                [float(row["reported_wrist_reuse_pct"]) for row in episodes]
            ),
        },
        "by_task": {
            str(task_id): {
                "successes": sum(
                    1 for row in episodes if row["task_id"] == task_id and row["success"]
                ),
                "episodes": sum(1 for row in episodes if row["task_id"] == task_id),
                "mean_step_ms": avg(
                    [float(row["average_step_ms"]) for row in episodes if row["task_id"] == task_id]
                ),
            }
            for task_id in TASK_IDS
        },
        "timing_trace": {
            "record_count": len(timing_records),
            "timing": timing,
            "counts": counts,
        },
        "kv_trace": {
            "record_count": len(kv_summaries),
            "mean_requested_move_count": avg(
                [float(row["requested_move_count"]) for row in kv_summaries]
            ),
            "mean_applied_move_count": avg(
                [float(row["applied_move_count"]) for row in kv_summaries]
            ),
        },
    }


def pct_change(before: float, after: float) -> float:
    return 100.0 * (after - before) / before if before else 0.0


def build_payload() -> dict[str, Any]:
    before = summarize_family(BEFORE_ROOT, "Before batched capture")
    after = summarize_family(AFTER_ROOT, "After batched capture")
    before_timing = before["timing_trace"]["timing"]
    after_timing = after["timing_trace"]["timing"]
    comparisons = {}
    for key in (
        "capture_frames_ms",
        "before_get_action_ms",
        "geometry_join_ms",
        "correspondence_ms",
        "kv_move_staging_ms",
        "wrist_risk_decision_ms",
        "model_action_ms",
    ):
        before_value = before_timing[key]["mean_all_ms"]
        after_value = after_timing[key]["mean_all_ms"]
        comparisons[key] = {
            "before_mean_ms": before_value,
            "after_mean_ms": after_value,
            "delta_ms": after_value - before_value,
            "delta_pct": pct_change(before_value, after_value),
        }
    return {
        "scope": {
            "date": "2026-10-01",
            "suite": "LIBERO-Spatial",
            "task_ids": TASK_IDS,
            "seeds": [7, 11, 13],
            "mode": MODE,
            "physical_gpu": 7,
            "gpu_training_launched": False,
        },
        "before": before,
        "after": after,
        "comparisons": comparisons,
        "finding": {
            "summary": "Batched two-camera frame capture preserved 12/12 success and cut measured frame-capture overhead by about half.",
            "main_result": "capture_frames_ms improved from 9.49 ms/query to 4.37 ms/query.",
            "next_step": "Use the batched path in future Stage 1 runs and look next at geometry join/correspondence if more CPU-side savings are needed.",
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    before = payload["before"]
    after = payload["after"]
    cmp = payload["comparisons"]
    rows = [
        "| metric | before | after | delta |",
        "|---|---:|---:|---:|",
        f"| success | {before['aggregate']['successes']}/{before['aggregate']['episodes']} | {after['aggregate']['successes']}/{after['aggregate']['episodes']} | 0 |",
        f"| mean step ms | {before['aggregate']['mean_step_ms']:.2f} | {after['aggregate']['mean_step_ms']:.2f} | {after['aggregate']['mean_step_ms'] - before['aggregate']['mean_step_ms']:+.2f} |",
        f"| frame capture ms/query | {cmp['capture_frames_ms']['before_mean_ms']:.2f} | {cmp['capture_frames_ms']['after_mean_ms']:.2f} | {cmp['capture_frames_ms']['delta_pct']:+.1f}% |",
        f"| before-get-action ms/query | {cmp['before_get_action_ms']['before_mean_ms']:.2f} | {cmp['before_get_action_ms']['after_mean_ms']:.2f} | {cmp['before_get_action_ms']['delta_pct']:+.1f}% |",
        f"| geometry join ms/query | {cmp['geometry_join_ms']['before_mean_ms']:.2f} | {cmp['geometry_join_ms']['after_mean_ms']:.2f} | {cmp['geometry_join_ms']['delta_pct']:+.1f}% |",
        f"| correspondence ms/query | {cmp['correspondence_ms']['before_mean_ms']:.2f} | {cmp['correspondence_ms']['after_mean_ms']:.2f} | {cmp['correspondence_ms']['delta_pct']:+.1f}% |",
        f"| KV transport records | {before['kv_trace']['record_count']} | {after['kv_trace']['record_count']} | 0 |",
    ]
    return "\n".join(
        [
            "# Stage 1 Batched-Capture Profile",
            "",
            "Date: 2026-10-01",
            "",
            "## Scope",
            "",
            "- Suite: LIBERO-Spatial.",
            "- Tasks: `0, 1, 2, 9`; seeds `7, 11, 13`.",
            "- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.",
            "- Physical GPU: `7`, after occupancy check and user approval.",
            "- No existing `michael` process was killed, stopped, or modified.",
            "- No GPU training was launched.",
            "",
            "## Result",
            "",
            *rows,
            "",
            "## Interpretation",
            "",
            "- The optimization worked on the intended bottleneck: calibrated frame capture dropped from `9.49 ms/query` to `4.37 ms/query`.",
            "- Success stayed at `12/12`, and the explicit KV transport path still produced `9` records.",
            "- Overall mean step time improved by `13.70 ms`, but this is still a shared-GPU measurement and should not be treated as a final latency claim.",
            "- The next CPU-side targets are geometry join and token correspondence; the next systems target is a cleaner profiling window.",
            "",
        ]
    )


def render_svg(payload: dict[str, Any]) -> str:
    cmp = payload["comparisons"]
    bars = [
        ("capture before", cmp["capture_frames_ms"]["before_mean_ms"], "#8a6f4d"),
        ("capture after", cmp["capture_frames_ms"]["after_mean_ms"], "#4d7c8a"),
        ("join after", cmp["geometry_join_ms"]["after_mean_ms"], "#5f7f3b"),
        ("corr after", cmp["correspondence_ms"]["after_mean_ms"], "#7b5ea7"),
    ]
    width = 920
    height = 380
    max_value = max(value for _, value, _ in bars) * 1.2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="920" height="380" fill="#f8f6ef"/>',
        '<text x="40" y="42" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#1d2528">Batched Capture Optimization</text>',
        '<text x="40" y="70" font-family="Arial, sans-serif" font-size="14" fill="#445055">12/12 success retained; frame capture overhead cut by about half</text>',
    ]
    for idx, (label, value, color) in enumerate(bars):
        y = 110 + idx * 55
        w = 590 * value / max_value
        parts.extend(
            [
                f'<text x="40" y="{y + 22}" font-family="Arial, sans-serif" font-size="14" fill="#1d2528">{label}</text>',
                f'<rect x="170" y="{y}" width="{w:.1f}" height="32" rx="5" fill="{color}"/>',
                f'<text x="{182 + w:.1f}" y="{y + 22}" font-family="Arial, sans-serif" font-size="14" font-weight="700" fill="#1d2528">{value:.2f} ms/query</text>',
            ]
        )
    parts.extend(
        [
            '<text x="40" y="345" font-family="Arial, sans-serif" font-size="13" fill="#445055">Use the batched capture path for future Stage 1 runs; next CPU targets are geometry join and correspondence.</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)


def main() -> None:
    payload = build_payload()
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    VISUAL_SVG.write_text(render_svg(payload), encoding="utf-8")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {REPORT_JSON}")
    print(f"Wrote {VISUAL_SVG}")


if __name__ == "__main__":
    main()
