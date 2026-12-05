#!/usr/bin/env python3
"""Generate the Stage 1 mixed-subset timing profile report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "artifacts/remote/stage1-kv-dynamic-wrist-risk-mixed-profile-timing"
MODE = "kv-transport-inline-filter-dynamic-wrist-risk"
REPORT_MD = ROOT / "analysis/stage1_mixed_profile_timing_20261001.md"
REPORT_JSON = ROOT / "analysis/stage1_mixed_profile_timing_20261001.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_mixed_profile_timing_20261001.svg"

METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)
SUCCESS_RE = re.compile(r"Success:\s+(?P<success>True|False)")
TASK_IDS = [0, 1, 2, 9]


def avg(values: list[float]) -> float:
    return mean(values) if values else 0.0


def std(values: list[float]) -> float:
    return pstdev(values) if values else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def collect_run_dirs() -> list[Path]:
    mode_root = RUN_ROOT / MODE
    run_dirs = sorted(path for path in mode_root.iterdir() if path.is_dir())
    if len(run_dirs) != 3:
        raise ValueError(f"Expected 3 seed runs under {mode_root}, found {len(run_dirs)}")
    return run_dirs


def seed_from_run_dir(run_dir: Path) -> int:
    match = re.search(r"seed-(\d+)", run_dir.name)
    if not match:
        raise ValueError(f"Could not parse seed from {run_dir}")
    return int(match.group(1))


def parse_stdout(run_dir: Path) -> list[dict[str, Any]]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    metrics = list(METRIC_RE.finditer(text))
    successes = list(SUCCESS_RE.finditer(text))
    if len(metrics) != len(TASK_IDS) or len(successes) != len(TASK_IDS):
        raise ValueError(
            f"Expected {len(TASK_IDS)} metrics/successes in {run_dir}, "
            f"found {len(metrics)} metrics and {len(successes)} successes"
        )
    seed = seed_from_run_dir(run_dir)
    rows = []
    for task_id, metric, success in zip(TASK_IDS, metrics, successes, strict=True):
        rows.append(
            {
                "seed": seed,
                "task_id": task_id,
                "success": success.group("success") == "True",
                "average_step_ms": float(metric.group("step_ms")),
                "control_frequency_hz": float(metric.group("hz")),
                "reported_primary_reuse_pct": float(metric.group("primary")),
                "reported_wrist_reuse_pct": float(metric.group("wrist")),
            }
        )
    return rows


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
    counts = {}
    for key in count_keys:
        values = [int(row.get("counts", {}).get(key, 0)) for row in records]
        counts[key] = {
            "sum": sum(values),
            "mean": avg([float(value) for value in values]),
        }
    return {
        "record_count": len(records),
        "timing": timing,
        "counts": counts,
    }


def summarize_kv(records: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = [row["transport_summary"] for row in records if "transport_summary" in row]
    return {
        "record_count": len(summaries),
        "mean_applied_move_count": avg([float(row["applied_move_count"]) for row in summaries]),
        "min_applied_move_count": min([int(row["applied_move_count"]) for row in summaries], default=0),
        "max_applied_move_count": max([int(row["applied_move_count"]) for row in summaries], default=0),
        "mean_requested_move_count": avg([float(row["requested_move_count"]) for row in summaries]),
        "by_seed": {
            str(seed): sum(1 for row in records if int(row["seed"]) == seed)
            for seed in sorted({int(row["seed"]) for row in records})
        },
    }


def build_payload() -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []
    kv_records: list[dict[str, Any]] = []
    for run_dir in collect_run_dirs():
        seed = seed_from_run_dir(run_dir)
        episodes.extend(parse_stdout(run_dir))
        for record in load_jsonl(run_dir / "vla_cache_geometry_timing_trace.jsonl"):
            record["seed"] = seed
            timing_records.append(record)
        for record in load_jsonl(run_dir / "vla_cache_kv_transport_trace.jsonl"):
            record["seed"] = seed
            kv_records.append(record)

    step_values = [float(row["average_step_ms"]) for row in episodes]
    by_task = {}
    for task_id in TASK_IDS:
        rows = [row for row in episodes if int(row["task_id"]) == task_id]
        by_task[str(task_id)] = {
            "successes": sum(1 for row in rows if row["success"]),
            "episodes": len(rows),
            "mean_step_ms": avg([float(row["average_step_ms"]) for row in rows]),
            "mean_control_hz": avg([float(row["control_frequency_hz"]) for row in rows]),
        }

    return {
        "scope": {
            "date": "2026-10-01",
            "suite": "LIBERO-Spatial",
            "task_ids": TASK_IDS,
            "seeds": sorted({int(row["seed"]) for row in episodes}),
            "mode": MODE,
            "physical_gpu": 7,
            "gpu_training_launched": False,
            "remote_root": "/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-mixed-profile-timing",
            "local_root": str(RUN_ROOT),
        },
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
        "by_task": by_task,
        "timing_trace": summarize_timing(timing_records),
        "kv_trace": summarize_kv(kv_records),
        "finding": {
            "summary": "Mixed-subset timing preserved 12/12 success and exercised explicit KV transport.",
            "main_timing_result": "GeoReuse CPU-side measured overhead is dominated by calibrated frame capture, then geometry join and correspondence; risk decisions and KV staging are small.",
            "next_step": "Optimize calibrated frame capture and reduce shared-GPU timing noise before making final latency claims.",
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    aggregate = payload["aggregate"]
    timing = payload["timing_trace"]["timing"]
    counts = payload["timing_trace"]["counts"]
    kv = payload["kv_trace"]
    by_task_rows = [
        "| task | success | mean step ms | mean Hz |",
        "|---:|---:|---:|---:|",
        *[
            f"| {task_id} | {row['successes']}/{row['episodes']} | {row['mean_step_ms']:.2f} | {row['mean_control_hz']:.2f} |"
            for task_id, row in payload["by_task"].items()
        ],
    ]
    timing_rows = [
        "| bucket | mean per query ms | nonzero records |",
        "|---|---:|---:|",
        f"| model action wrapper | {timing['model_action_ms']['mean_all_ms']:.2f} | {timing['model_action_ms']['nonzero_records']} |",
        f"| frame capture | {timing['capture_frames_ms']['mean_all_ms']:.2f} | {timing['capture_frames_ms']['nonzero_records']} |",
        f"| geometry join | {timing['geometry_join_ms']['mean_all_ms']:.2f} | {timing['geometry_join_ms']['nonzero_records']} |",
        f"| token correspondence | {timing['correspondence_ms']['mean_all_ms']:.2f} | {timing['correspondence_ms']['nonzero_records']} |",
        f"| KV move staging | {timing['kv_move_staging_ms']['mean_all_ms']:.2f} | {timing['kv_move_staging_ms']['nonzero_records']} |",
        f"| wrist-risk decision | {timing['wrist_risk_decision_ms']['mean_all_ms']:.2f} | {timing['wrist_risk_decision_ms']['nonzero_records']} |",
    ]
    return "\n".join(
        [
            "# Stage 1 Mixed-Subset Timing Profile",
            "",
            "Date: 2026-10-01",
            "",
            "## Scope",
            "",
            "- Suite: LIBERO-Spatial.",
            "- Tasks: `0, 1, 2, 9`.",
            "- Seeds: `7, 11, 13`; one trial per task/seed.",
            "- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.",
            "- Physical GPU: `7`, after occupancy check and user approval.",
            "- No GPU training was launched.",
            "",
            "## Result",
            "",
            f"- Success: `{aggregate['successes']}/{aggregate['episodes']}`.",
            f"- Mean step time: `{aggregate['mean_step_ms']:.2f} ms`.",
            f"- Primary reuse: `{aggregate['mean_primary_reuse_pct']:.2f}%`.",
            f"- Wrist reuse: `{aggregate['mean_wrist_reuse_pct']:.2f}%`.",
            f"- Timing records: `{payload['timing_trace']['record_count']}`.",
            f"- KV transport records: `{kv['record_count']}`.",
            f"- Mean requested/applied KV moves: `{kv['mean_requested_move_count']:.2f}` / `{kv['mean_applied_move_count']:.2f}`.",
            "",
            "Task breakdown:",
            "",
            *by_task_rows,
            "",
            "Timing buckets:",
            "",
            *timing_rows,
            "",
            "Count totals:",
            "",
            f"- Geometry join calls: `{counts['geometry_join_calls']['sum']}`.",
            f"- Geometry join cache hits: `{counts['geometry_join_cache_hits']['sum']}`.",
            f"- KV move staging calls: `{counts['kv_move_staging_calls']['sum']}`.",
            f"- KV move staging moves: `{counts['kv_move_staging_moves']['sum']}`.",
            "",
            "## Interpretation",
            "",
            "- This run is more useful than task9-only profiling because it generated real KV transport records.",
            "- The measured GeoReuse CPU path is not dominated by JSON tracing. The largest GeoReuse-side bucket is calibrated frame capture, followed by geometry join and correspondence.",
            "- The model action wrapper dominates absolute per-query time, but that includes upstream model/runtime work and shared-GPU contention, so final latency claims still need a cleaner profiling window.",
            "- Task `0` was slow in every seed because it includes the first rollout after model load/warmup in each seed run.",
            "",
            "## Next Step",
            "",
            "Optimize calibrated frame capture and rerun the mixed subset during a cleaner GPU window before final latency claims.",
            "",
        ]
    )


def render_svg(payload: dict[str, Any]) -> str:
    timing = payload["timing_trace"]["timing"]
    bars = [
        ("capture", timing["capture_frames_ms"]["mean_all_ms"], "#4d7c8a"),
        ("geometry join", timing["geometry_join_ms"]["mean_all_ms"], "#8a6f4d"),
        ("correspondence", timing["correspondence_ms"]["mean_all_ms"], "#5f7f3b"),
        ("KV staging", timing["kv_move_staging_ms"]["mean_all_ms"], "#7b5ea7"),
        ("risk gate", timing["wrist_risk_decision_ms"]["mean_all_ms"], "#b24c3e"),
    ]
    width = 920
    height = 430
    chart_left = 150
    chart_top = 105
    bar_h = 34
    gap = 24
    max_value = max(value for _, value, _ in bars) * 1.25
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="920" height="430" fill="#f8f6ef"/>',
        '<text x="40" y="42" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#1d2528">Mixed-Subset Timing Profile</text>',
        '<text x="40" y="70" font-family="Arial, sans-serif" font-size="14" fill="#445055">LIBERO-Spatial tasks 0/1/2/9, seeds 7/11/13, KV dynamic wrist-risk</text>',
    ]
    for idx, (label, value, color) in enumerate(bars):
        y = chart_top + idx * (bar_h + gap)
        w = 560 * value / max_value
        parts.extend(
            [
                f'<text x="40" y="{y + 23}" font-family="Arial, sans-serif" font-size="14" fill="#1d2528">{label}</text>',
                f'<rect x="{chart_left}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="5" fill="{color}"/>',
                f'<text x="{chart_left + w + 12:.1f}" y="{y + 23}" font-family="Arial, sans-serif" font-size="14" font-weight="700" fill="#1d2528">{value:.2f} ms/query</text>',
            ]
        )
    parts.extend(
        [
            '<text x="40" y="385" font-family="Arial, sans-serif" font-size="13" fill="#445055">12/12 success, 9 KV transport records. Frame capture is the main GeoReuse-side optimization target.</text>',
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
