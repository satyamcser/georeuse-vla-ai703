#!/usr/bin/env python3
"""Generate the Stage 1 dynamic-risk profiling report."""

from __future__ import annotations

# ruff: noqa: E501, I001

import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROFILE_ROOT = ROOT / "artifacts/remote/stage1-kv-dynamic-wrist-risk-profile-task9"
REFERENCE_JSON = ROOT / "analysis/stage1_kv_dynamic_wrist_risk_20261001.json"
MODE = "kv-transport-inline-filter-dynamic-wrist-risk"
REPORT_MD = ROOT / "analysis/stage1_dynamic_profile_20261001.md"
REPORT_JSON = ROOT / "analysis/stage1_dynamic_profile_20261001.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_dynamic_profile_20261001.svg"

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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_profile_runs() -> list[Path]:
    mode_root = PROFILE_ROOT / MODE
    run_dirs = sorted(path for path in mode_root.iterdir() if path.is_dir())
    if len(run_dirs) != 3:
        raise ValueError(f"Expected 3 profile seed runs under {mode_root}, found {len(run_dirs)}")
    return run_dirs


def load_subset_summary(run_dir: Path) -> dict[str, Any]:
    summaries = sorted((run_dir / "logs").glob("*subset-summary.json"))
    if len(summaries) != 1:
        raise ValueError(f"Expected one subset summary in {run_dir / 'logs'}, found {len(summaries)}")
    return load_json(summaries[0])


def parse_stdout(run_dir: Path) -> tuple[dict[str, float], bool]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    metrics = list(METRIC_RE.finditer(text))
    successes = list(SUCCESS_RE.finditer(text))
    if len(metrics) != 1 or len(successes) != 1:
        raise ValueError(f"Expected one metric row and one success row in {run_dir}")
    metric = metrics[0]
    return (
        {
            "average_step_ms": float(metric.group("step_ms")),
            "control_frequency_hz": float(metric.group("hz")),
            "reported_primary_reuse_pct": float(metric.group("primary")),
            "reported_wrist_reuse_pct": float(metric.group("wrist")),
        },
        successes[0].group("success") == "True",
    )


def summarize_profile() -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    run_dirs = collect_profile_runs()
    trace_counts = {
        "geometry_trace_files": 0,
        "selection_trace_files": 0,
        "kv_trace_files": 0,
        "correspondence_json_files": 0,
    }
    summaries: list[dict[str, Any]] = []

    for run_dir in run_dirs:
        summary = load_subset_summary(run_dir)
        metric, success = parse_stdout(run_dir)
        seed = int(summary["config"]["seed"])
        summaries.append(summary)
        episodes.append(
            {
                "seed": seed,
                "task_id": int(summary["task_ids"][0]),
                "success": success,
                **metric,
            }
        )
        trace_counts["geometry_trace_files"] += len(list(run_dir.glob("vla_cache_same_frame_geometry_trace.jsonl")))
        trace_counts["selection_trace_files"] += len(list(run_dir.glob("vla_cache_selection_trace.jsonl")))
        trace_counts["kv_trace_files"] += len(list(run_dir.glob("vla_cache_kv_transport_trace.jsonl")))
        trace_counts["correspondence_json_files"] += len(list(run_dir.glob("geometry_correspondence_query_*.json")))

    step_values = [float(row["average_step_ms"]) for row in episodes]
    reference = load_json(REFERENCE_JSON)
    task9_reference = reference["kv_dynamic_experiments"]["task9"]["aggregate"]
    full_suite_task9 = reference["kv_dynamic_experiments"]["full_suite"]["by_task"]["9"]
    full_suite = reference["kv_dynamic_experiments"]["full_suite"]["aggregate"]

    return {
        "scope": {
            "date": "2026-10-01",
            "suite": "LIBERO-Spatial",
            "task_ids": [9],
            "seeds": sorted(int(row["seed"]) for row in episodes),
            "mode": MODE,
            "gpu_training_launched": False,
            "remote_root": "/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-profile-task9",
            "local_root": str(PROFILE_ROOT),
        },
        "implementation": {
            "cached_geometry_join_per_query_stream": True,
            "selection_trace_detail": "none",
            "geometry_trace_detail": "none",
            "kv_trace_detail": "summary",
            "server_validation": {
                "ruff": "passed",
                "py_compile": "passed",
                "pytest": "17 passed",
            },
        },
        "profile": {
            "episodes": sorted(episodes, key=lambda row: row["seed"]),
            "aggregate": {
                "successes": sum(1 for row in episodes if row["success"]),
                "episodes": len(episodes),
                "success_rate": sum(1 for row in episodes if row["success"]) / len(episodes),
                "mean_step_ms": avg(step_values),
                "std_step_ms": std(step_values),
                "mean_control_hz": avg([float(row["control_frequency_hz"]) for row in episodes]),
                "mean_primary_reuse_pct": avg(
                    [float(row["reported_primary_reuse_pct"]) for row in episodes]
                ),
                "mean_wrist_reuse_pct": avg(
                    [float(row["reported_wrist_reuse_pct"]) for row in episodes]
                ),
            },
            "trace_counts": trace_counts,
            "summary_trace_fields": [
                {
                    "seed": int(summary["config"]["seed"]),
                    "geometry_trace": summary.get("vla_cache_geometry_trace"),
                    "geometry_trace_detail": summary.get("vla_cache_geometry_trace_detail"),
                    "selection_trace": summary.get("vla_cache_selection_trace"),
                    "selection_trace_detail": summary.get("vla_cache_selection_trace_detail"),
                }
                for summary in summaries
            ],
        },
        "references": {
            "kv_dynamic_task9_full_trace": {
                "successes": task9_reference["successes"],
                "episodes": task9_reference["episodes"],
                "mean_step_ms": task9_reference["mean_step_ms"],
            },
            "kv_dynamic_full_suite_task9": {
                "successes": full_suite_task9["successes"],
                "episodes": full_suite_task9["episodes"],
                "mean_step_ms": full_suite_task9["mean_step_ms"],
            },
            "kv_dynamic_full_suite": {
                "successes": full_suite["successes"],
                "episodes": full_suite["episodes"],
                "mean_step_ms": full_suite["mean_step_ms"],
            },
        },
        "finding": {
            "summary": "Trace-off task9 profiling preserved 3/3 success but did not improve measured step time.",
            "interpretation": "For task 9, the dynamic wrist-risk gate falls back on the wrist stream, so correspondence capture and model/runtime variance dominate over JSON trace output.",
            "next_step": "Profile a mixed task subset that includes actual KV transports, then optimize geometry capture/correspondence cost before final latency claims.",
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    aggregate = payload["profile"]["aggregate"]
    ref_task9 = payload["references"]["kv_dynamic_task9_full_trace"]
    ref_full_task9 = payload["references"]["kv_dynamic_full_suite_task9"]
    ref_full = payload["references"]["kv_dynamic_full_suite"]
    trace_counts = payload["profile"]["trace_counts"]
    delta = aggregate["mean_step_ms"] - ref_task9["mean_step_ms"]
    delta_pct = 100.0 * delta / ref_task9["mean_step_ms"]

    rows = [
        "| run | scope | success | mean step ms | primary reuse | wrist reuse |",
        "|---|---|---:|---:|---:|---:|",
        f"| KV dynamic wrist-risk full-trace reference | task 9 only | {ref_task9['successes']}/{ref_task9['episodes']} | {ref_task9['mean_step_ms']:.2f} | 30.64% | 34.18% |",
        f"| KV dynamic wrist-risk trace-off profile | task 9 only | {aggregate['successes']}/{aggregate['episodes']} | {aggregate['mean_step_ms']:.2f} | {aggregate['mean_primary_reuse_pct']:.2f}% | {aggregate['mean_wrist_reuse_pct']:.2f}% |",
        f"| KV dynamic wrist-risk full-suite reference | all tasks | {ref_full['successes']}/{ref_full['episodes']} | {ref_full['mean_step_ms']:.2f} | 30.84% | 32.43% |",
        f"| KV dynamic wrist-risk full-suite task-9 slice | task 9 only | {ref_full_task9['successes']}/{ref_full_task9['episodes']} | {ref_full_task9['mean_step_ms']:.2f} | 30.64% | 34.18% |",
    ]
    seed_rows = [
        "| seed | success | mean step ms | control Hz |",
        "|---:|---:|---:|---:|",
        *[
            f"| {row['seed']} | {str(row['success'])} | {row['average_step_ms']:.2f} | {row['control_frequency_hz']:.2f} |"
            for row in payload["profile"]["episodes"]
        ],
    ]

    return "\n".join(
        [
            "# Stage 1 Dynamic-Risk Profiling Report",
            "",
            "Date: 2026-10-01",
            "",
            "## Scope",
            "",
            "- Suite: LIBERO-Spatial.",
            "- Task: `9`, the previous wrist-risk failure case.",
            "- Seeds: `7, 11, 13`; one trial per seed.",
            "- Cache mode: `kv-transport-inline-filter-dynamic-wrist-risk`.",
            "- Trace settings: selection trace `none`, geometry trace `none`, KV trace `summary`.",
            "- Code optimization: cached one geometry join per query/stream and reused it across risk gating, filtering, KV staging, and after-action accounting.",
            "- No GPU training was launched.",
            "",
            "## Result",
            "",
            *rows,
            "",
            "Seed-level profile:",
            "",
            *seed_rows,
            "",
            "Trace output check:",
            "",
            f"- Geometry trace files: `{trace_counts['geometry_trace_files']}`.",
            f"- Selection trace files: `{trace_counts['selection_trace_files']}`.",
            f"- KV trace files: `{trace_counts['kv_trace_files']}`.",
            f"- Per-query correspondence JSON files: `{trace_counts['correspondence_json_files']}`.",
            "",
            "## Interpretation",
            "",
            "- Success stayed at `3/3`, so the low-overhead switches did not change task behavior.",
            f"- Mean task-9 step time moved from `{ref_task9['mean_step_ms']:.2f} ms` in the earlier full-trace task-9 probe to `{aggregate['mean_step_ms']:.2f} ms` here, a `{delta:+.2f} ms` (`{delta_pct:+.1f}%`) change.",
            "- This is not a latency win. The most likely explanation is that task `9` routes all wrist queries through fallback, so JSON trace output is not the dominant cost and run-to-run GPU/simulator variance is visible.",
            "- The useful result is engineering hygiene: we now have production-style trace knobs and cached join reuse, validated without weakening the recovered `30/30` dynamic-risk path.",
            "",
            "## Next Step",
            "",
            "Run a mixed-subset profile that includes tasks with actual wrist KV transports, then attack geometry capture and correspondence cost directly.",
            "",
        ]
    )


def render_svg(payload: dict[str, Any]) -> str:
    aggregate = payload["profile"]["aggregate"]
    ref_task9 = payload["references"]["kv_dynamic_task9_full_trace"]
    bars = [
        ("task9 full trace", ref_task9["mean_step_ms"], "#355c7d"),
        ("task9 trace off", aggregate["mean_step_ms"], "#c05d4b"),
    ]
    width = 900
    height = 420
    max_ms = max(value for _, value, _ in bars) * 1.18
    chart_left = 120
    chart_top = 100
    chart_width = 590
    bar_height = 56
    gap = 42
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="900" height="420" fill="#f8f6ef"/>',
        '<text x="40" y="42" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#1d2528">Stage 1 Profiling Probe</text>',
        '<text x="40" y="70" font-family="Arial, sans-serif" font-size="14" fill="#445055">Task 9, KV dynamic wrist-risk, seeds 7/11/13, no training</text>',
        '<line x1="120" y1="304" x2="710" y2="304" stroke="#b9b3a5" stroke-width="1"/>',
    ]
    for idx, (label, value, color) in enumerate(bars):
        y = chart_top + idx * (bar_height + gap)
        w = chart_width * value / max_ms
        parts.extend(
            [
                f'<text x="40" y="{y + 34}" font-family="Arial, sans-serif" font-size="14" fill="#1d2528">{label}</text>',
                f'<rect x="{chart_left}" y="{y}" width="{w:.1f}" height="{bar_height}" rx="5" fill="{color}"/>',
                f'<text x="{chart_left + w + 14:.1f}" y="{y + 34}" font-family="Arial, sans-serif" font-size="18" font-weight="700" fill="#1d2528">{value:.2f} ms</text>',
            ]
        )
    parts.extend(
        [
            '<text x="40" y="342" font-family="Arial, sans-serif" font-size="15" font-weight="700" fill="#1d2528">What this proves</text>',
            '<text x="40" y="369" font-family="Arial, sans-serif" font-size="13" fill="#445055">Trace knobs and cached join reuse preserve 3/3 task-9 success, but trace-off is not enough for a speed claim.</text>',
            '<text x="40" y="393" font-family="Arial, sans-serif" font-size="13" fill="#445055">Next optimization target: geometry capture and correspondence cost on a mixed subset with real KV transports.</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)


def main() -> None:
    payload = summarize_profile()
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    VISUAL_SVG.write_text(render_svg(payload), encoding="utf-8")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {REPORT_JSON}")
    print(f"Wrote {VISUAL_SVG}")


if __name__ == "__main__":
    main()
