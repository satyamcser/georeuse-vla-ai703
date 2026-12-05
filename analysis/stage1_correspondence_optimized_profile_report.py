#!/usr/bin/env python3
"""Compare Stage 1 batched capture against correspondence-optimized profiling."""

# ruff: noqa: E501

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = ROOT / "artifacts/remote"
BEFORE_ROOT = REMOTE_ROOT / "stage1-kv-dynamic-wrist-risk-mixed-profile-batched-capture"
AFTER_ROOT = REMOTE_ROOT / "stage1-kv-dynamic-wrist-risk-mixed-profile-correspondence-optimized"
MODE = "kv-transport-inline-filter-dynamic-wrist-risk"
REPORT_MD = ROOT / "analysis/stage1_correspondence_optimized_profile_20261002.md"
REPORT_JSON = ROOT / "analysis/stage1_correspondence_optimized_profile_20261002.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_correspondence_optimized_profile_20261002.svg"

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
        raise ValueError(
            f"Expected {len(TASK_IDS)} metrics/success rows in {run_dir}, "
            f"found {len(metrics)} metrics and {len(successes)} successes"
        )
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


def summarize_timing(records: list[dict[str, Any]]) -> dict[str, Any]:
    timing_keys = sorted({key for row in records for key in row.get("timing_ms", {})})
    count_keys = sorted({key for row in records for key in row.get("counts", {})})
    timing = {}
    for key in timing_keys:
        values = [float(row.get("timing_ms", {}).get(key, 0.0)) for row in records]
        nonzero = [value for value in values if value]
        timing[key] = {
            "mean_all_ms": avg(values),
            "mean_nonzero_ms": avg(nonzero),
            "nonzero_records": len(nonzero),
        }
    counts = {
        key: {
            "sum": sum(int(row.get("counts", {}).get(key, 0)) for row in records),
            "mean": avg([float(row.get("counts", {}).get(key, 0)) for row in records]),
        }
        for key in count_keys
    }
    return {"record_count": len(records), "timing": timing, "counts": counts}


def summarize_kv(records: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = [row["transport_summary"] for row in records if "transport_summary" in row]
    return {
        "record_count": len(summaries),
        "mean_requested_move_count": avg([float(row["requested_move_count"]) for row in summaries]),
        "mean_applied_move_count": avg([float(row["applied_move_count"]) for row in summaries]),
        "min_applied_move_count": min([int(row["applied_move_count"]) for row in summaries], default=0),
        "max_applied_move_count": max([int(row["applied_move_count"]) for row in summaries], default=0),
        "by_seed": {
            str(seed): sum(1 for row in records if int(row["seed"]) == seed)
            for seed in sorted({int(row["seed"]) for row in records})
        },
    }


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

    step_values = [float(row["average_step_ms"]) for row in episodes]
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
            "mean_primary_reuse_pct": avg([float(row["reported_primary_reuse_pct"]) for row in episodes]),
            "mean_wrist_reuse_pct": avg([float(row["reported_wrist_reuse_pct"]) for row in episodes]),
        },
        "by_task": {
            str(task_id): {
                "successes": sum(1 for row in episodes if row["task_id"] == task_id and row["success"]),
                "episodes": sum(1 for row in episodes if row["task_id"] == task_id),
                "mean_step_ms": avg([float(row["average_step_ms"]) for row in episodes if row["task_id"] == task_id]),
            }
            for task_id in TASK_IDS
        },
        "timing_trace": summarize_timing(timing_records),
        "kv_trace": summarize_kv(kv_records),
    }


def pct_change(before: float, after: float) -> float:
    return 100.0 * (after - before) / before if before else 0.0


def metric_comparison(before: dict[str, Any], after: dict[str, Any], key: str) -> dict[str, float]:
    before_value = before["timing_trace"]["timing"][key]["mean_all_ms"]
    after_value = after["timing_trace"]["timing"][key]["mean_all_ms"]
    return {
        "before_mean_ms": before_value,
        "after_mean_ms": after_value,
        "delta_ms": after_value - before_value,
        "delta_pct": pct_change(before_value, after_value),
    }


def build_payload() -> dict[str, Any]:
    before = summarize_family(BEFORE_ROOT, "Batched frame capture")
    after = summarize_family(AFTER_ROOT, "Correspondence optimized")
    comparisons = {
        key: metric_comparison(before, after, key)
        for key in (
            "capture_frames_ms",
            "before_get_action_ms",
            "geometry_join_ms",
            "correspondence_ms",
            "kv_move_staging_ms",
            "wrist_risk_decision_ms",
            "model_action_ms",
        )
    }
    before_step = before["aggregate"]["mean_step_ms"]
    after_step = after["aggregate"]["mean_step_ms"]
    comparisons["mean_step_ms"] = {
        "before_mean_ms": before_step,
        "after_mean_ms": after_step,
        "delta_ms": after_step - before_step,
        "delta_pct": pct_change(before_step, after_step),
    }
    return {
        "scope": {
            "date": "2026-10-02",
            "suite": "LIBERO-Spatial",
            "task_ids": TASK_IDS,
            "seeds": [7, 11, 13],
            "mode": MODE,
            "host": "143.248.201.62",
            "physical_gpu": 7,
            "gpu_training_launched": False,
            "remote_root": "/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-mixed-profile-correspondence-optimized",
            "local_root": str(AFTER_ROOT),
        },
        "before": before,
        "after": after,
        "comparisons": comparisons,
        "finding": {
            "summary": "Correspondence CPU optimization preserved 12/12 success and reduced the measured correspondence bucket, but end-to-end step timing remains noisy.",
            "main_result": "Token correspondence fell from 1.50 ms/query to 0.77 ms/query, while geometry join stayed roughly flat.",
            "caution": "This is still a short mixed-subset profile, not a final latency claim against official VLA-Cache.",
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    before = payload["before"]
    after = payload["after"]
    cmp = payload["comparisons"]
    rows = [
        "| metric | batched capture | correspondence optimized | delta |",
        "|---|---:|---:|---:|",
        f"| success | {before['aggregate']['successes']}/{before['aggregate']['episodes']} | {after['aggregate']['successes']}/{after['aggregate']['episodes']} | 0 |",
        f"| mean step ms | {before['aggregate']['mean_step_ms']:.2f} | {after['aggregate']['mean_step_ms']:.2f} | {cmp['mean_step_ms']['delta_ms']:+.2f} ms ({cmp['mean_step_ms']['delta_pct']:+.1f}%) |",
        f"| primary reuse | {before['aggregate']['mean_primary_reuse_pct']:.2f}% | {after['aggregate']['mean_primary_reuse_pct']:.2f}% | {after['aggregate']['mean_primary_reuse_pct'] - before['aggregate']['mean_primary_reuse_pct']:+.2f} pp |",
        f"| wrist reuse | {before['aggregate']['mean_wrist_reuse_pct']:.2f}% | {after['aggregate']['mean_wrist_reuse_pct']:.2f}% | {after['aggregate']['mean_wrist_reuse_pct'] - before['aggregate']['mean_wrist_reuse_pct']:+.2f} pp |",
        f"| timing records | {before['timing_trace']['record_count']} | {after['timing_trace']['record_count']} | {after['timing_trace']['record_count'] - before['timing_trace']['record_count']:+d} |",
        f"| KV transport records | {before['kv_trace']['record_count']} | {after['kv_trace']['record_count']} | {after['kv_trace']['record_count'] - before['kv_trace']['record_count']:+d} |",
        f"| frame capture ms/query | {cmp['capture_frames_ms']['before_mean_ms']:.2f} | {cmp['capture_frames_ms']['after_mean_ms']:.2f} | {cmp['capture_frames_ms']['delta_pct']:+.1f}% |",
        f"| before-get-action ms/query | {cmp['before_get_action_ms']['before_mean_ms']:.2f} | {cmp['before_get_action_ms']['after_mean_ms']:.2f} | {cmp['before_get_action_ms']['delta_pct']:+.1f}% |",
        f"| geometry join ms/query | {cmp['geometry_join_ms']['before_mean_ms']:.2f} | {cmp['geometry_join_ms']['after_mean_ms']:.2f} | {cmp['geometry_join_ms']['delta_pct']:+.1f}% |",
        f"| correspondence ms/query | {cmp['correspondence_ms']['before_mean_ms']:.2f} | {cmp['correspondence_ms']['after_mean_ms']:.2f} | {cmp['correspondence_ms']['delta_pct']:+.1f}% |",
        f"| KV staging ms/query | {cmp['kv_move_staging_ms']['before_mean_ms']:.2f} | {cmp['kv_move_staging_ms']['after_mean_ms']:.2f} | {cmp['kv_move_staging_ms']['delta_pct']:+.1f}% |",
        f"| wrist-risk ms/query | {cmp['wrist_risk_decision_ms']['before_mean_ms']:.2f} | {cmp['wrist_risk_decision_ms']['after_mean_ms']:.2f} | {cmp['wrist_risk_decision_ms']['delta_pct']:+.1f}% |",
    ]
    task_rows = [
        "| task | success | optimized mean step ms |",
        "|---:|---:|---:|",
        *[
            f"| {task_id} | {row['successes']}/{row['episodes']} | {row['mean_step_ms']:.2f} |"
            for task_id, row in after["by_task"].items()
        ],
    ]
    return "\n".join(
        [
            "# Stage 1 Correspondence-Optimized Profile",
            "",
            "Date: 2026-10-02",
            "",
            "## Scope",
            "",
            "- Suite: LIBERO-Spatial.",
            "- Tasks: `0, 1, 2, 9`; seeds `7, 11, 13`; one trial per task/seed.",
            "- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.",
            "- Host/GPU: `143.248.201.62`, physical GPU `7`.",
            "- Run type: non-training evaluation/profile.",
            "- Other users' processes were not killed, stopped, or modified.",
            "",
            "## Result",
            "",
            *rows,
            "",
            "Optimized task breakdown:",
            "",
            *task_rows,
            "",
            "## Interpretation",
            "",
            "- The optimized correspondence code preserved `12/12` success on the same mixed subset.",
            f"- The intended CPU bucket improved: token correspondence dropped from `{cmp['correspondence_ms']['before_mean_ms']:.2f} ms/query` to `{cmp['correspondence_ms']['after_mean_ms']:.2f} ms/query`.",
            "- Geometry join stayed essentially flat, so it is now a clearer next CPU-side target.",
            "- Mean step time is lower than the previous batched-capture profile, but the first episode of each seed still carries warmup/runtime noise; treat this as profile evidence, not a final official speedup claim.",
            f"- The explicit KV transport path still fired: `{after['kv_trace']['record_count']}` KV transport records, with `{after['kv_trace']['mean_requested_move_count']:.2f}` mean requested/applied moves.",
            "",
        ]
    )


def render_svg(payload: dict[str, Any]) -> str:
    cmp = payload["comparisons"]
    bars = [
        ("corr before", cmp["correspondence_ms"]["before_mean_ms"], "#8a6f4d"),
        ("corr after", cmp["correspondence_ms"]["after_mean_ms"], "#4d7c8a"),
        ("join before", cmp["geometry_join_ms"]["before_mean_ms"], "#9a5d5d"),
        ("join after", cmp["geometry_join_ms"]["after_mean_ms"], "#5f7f3b"),
        ("frame after", cmp["capture_frames_ms"]["after_mean_ms"], "#7b5ea7"),
    ]
    max_value = max(value for _, value, _ in bars)
    width = 760
    height = 330
    chart_x = 180
    chart_w = 500
    rows = []
    for idx, (label, value, color) in enumerate(bars):
        y = 95 + idx * 38
        bar_w = 0 if max_value == 0 else int(chart_w * value / max_value)
        rows.append(
            f'<text x="28" y="{y + 17}" font-size="14" fill="#222">{label}</text>'
            f'<rect x="{chart_x}" y="{y}" width="{bar_w}" height="24" rx="3" fill="{color}"/>'
            f'<text x="{chart_x + bar_w + 8}" y="{y + 17}" font-size="13" fill="#222">{value:.2f} ms</text>'
        )
    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="330" viewBox="0 0 760 330">',
            '<rect width="760" height="330" fill="#fbfaf7"/>',
            '<text x="28" y="38" font-size="23" font-weight="700" fill="#1d2b2a">Stage 1 correspondence optimization</text>',
            '<text x="28" y="64" font-size="14" fill="#4a5552">Mixed LIBERO-Spatial subset, 12/12 success; non-training profile</text>',
            *rows,
            '<text x="28" y="304" font-size="13" fill="#4a5552">Correspondence bucket improved; final latency claims still require broader controlled profiling.</text>',
            "</svg>",
        ]
    )


def main() -> None:
    payload = build_payload()
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    VISUAL_SVG.write_text(render_svg(payload), encoding="utf-8")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {REPORT_JSON}")
    print(f"Wrote {VISUAL_SVG}")


if __name__ == "__main__":
    main()
