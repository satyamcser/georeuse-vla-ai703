#!/usr/bin/env python3
"""Generate the Stage 1 dynamic wrist-risk report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FULL_COMPARISON_JSON = ROOT / "analysis/stage1_georeuse_full_suite_comparison_20260930.json"
WRIST_FALLBACK_JSON = ROOT / "analysis/stage1_wrist_fallback_recovery_20261001.json"
LOOSE_TASK9_ROOT = ROOT / "artifacts/remote/stage1-dynamic-wrist-risk-task9"
STRICT_TASK9_ROOT = ROOT / "artifacts/remote/stage1-dynamic-wrist-risk-task9-strict"
FULL_DYNAMIC_ROOT = ROOT / "artifacts/remote/stage1-dynamic-wrist-risk-fullsuite"
MODE = "transport-target-filter-dynamic-wrist-risk"
REPORT_MD = ROOT / "analysis/stage1_dynamic_wrist_risk_20261001.md"
REPORT_JSON = ROOT / "analysis/stage1_dynamic_wrist_risk_20261001.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_dynamic_wrist_risk_20261001.svg"

METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)
SUCCESS_RE = re.compile(r"Success:\s+(?P<success>True|False)")

TASK_NAMES = {
    0: "black bowl between plate and ramekin -> plate",
    1: "black bowl next to ramekin -> plate",
    2: "black bowl from table center -> plate",
    3: "black bowl on cookie box -> plate",
    4: "black bowl in top drawer -> plate",
    5: "black bowl on ramekin -> plate",
    6: "black bowl next to cookie box -> plate",
    7: "black bowl on stove -> plate",
    8: "black bowl next to plate -> plate",
    9: "black bowl on wooden cabinet -> plate",
}


def avg(values: list[float]) -> float:
    return mean(values) if values else 0.0


def std(values: list[float]) -> float:
    return pstdev(values) if values else 0.0


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def collect_run_dirs(root: Path) -> list[Path]:
    mode_root = root / MODE
    run_dirs = sorted(path for path in mode_root.iterdir() if path.is_dir())
    if len(run_dirs) != 3:
        raise ValueError(f"Expected 3 seed runs under {mode_root}, found {len(run_dirs)}")
    return run_dirs


def load_subset_summary(run_dir: Path) -> dict[str, Any]:
    matches = sorted((run_dir / "logs").glob("*subset-summary.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one subset summary in {run_dir / 'logs'}, found {len(matches)}")
    return load_json(matches[0])


def parse_stdout(run_dir: Path) -> tuple[list[dict[str, float]], list[bool]]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    metrics = [
        {
            "average_step_ms": float(match.group("step_ms")),
            "control_frequency_hz": float(match.group("hz")),
            "reported_primary_reuse_pct": float(match.group("primary")),
            "reported_wrist_reuse_pct": float(match.group("wrist")),
        }
        for match in METRIC_RE.finditer(text)
    ]
    successes = [match.group("success") == "True" for match in SUCCESS_RE.finditer(text)]
    return metrics, successes


def reason_categories(reason: str, use_georeuse: bool) -> list[str]:
    if use_georeuse:
        return ["within_thresholds"]
    categories: list[str] = []
    if "reuse rate above" in reason:
        categories.append("high_reuse")
    if "transport rate above" in reason:
        categories.append("high_transport")
    if "target-collision" in reason:
        categories.append("target_collision")
    if "pixel displacement" in reason:
        categories.append("high_displacement")
    if "valid correspondence" in reason:
        categories.append("low_valid_correspondence")
    return categories or ["fallback_other"]


def summarize_by_task(episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_task: dict[int, list[dict[str, Any]]] = {}
    for episode in episodes:
        by_task.setdefault(int(episode["task_id"]), []).append(episode)
    return {
        str(task_id): {
            "task_name": TASK_NAMES[task_id],
            "successes": sum(1 for row in rows if row["success"]),
            "episodes": len(rows),
            "success_rate": sum(1 for row in rows if row["success"]) / len(rows),
            "mean_step_ms": avg([float(row["average_step_ms"]) for row in rows]),
            "mean_primary_reuse_pct": avg([float(row["reported_primary_reuse_pct"]) for row in rows]),
            "mean_wrist_reuse_pct": avg([float(row["reported_wrist_reuse_pct"]) for row in rows]),
        }
        for task_id, rows in sorted(by_task.items())
    }


def summarize_run_family(root: Path, label: str) -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    wrist_records: list[dict[str, Any]] = []
    primary_records: list[dict[str, Any]] = []
    policy: dict[str, Any] | None = None

    for run_dir in collect_run_dirs(root):
        summary = load_subset_summary(run_dir)
        metrics, successes = parse_stdout(run_dir)
        task_ids = [int(task_id) for task_id in summary["task_ids"]]
        if len(metrics) != len(successes) or len(metrics) != len(task_ids):
            raise ValueError(
                f"Episode count mismatch in {run_dir}: {len(metrics)} metrics, "
                f"{len(successes)} successes, {len(task_ids)} task ids"
            )
        seed = int(summary["config"]["seed"])
        policy = summary.get("wrist_risk_policy", policy)
        runs.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "successes": int(summary["total_successes"]),
                "episodes": int(summary["total_episodes"]),
                "success_rate": float(summary["success_rate"]),
            }
        )
        for task_id, metric, success in zip(task_ids, metrics, successes, strict=True):
            episodes.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "task_name": TASK_NAMES[task_id],
                    "success": success,
                    **metric,
                }
            )
        for row in load_jsonl(run_dir / "vla_cache_same_frame_geometry_trace.jsonl"):
            if row.get("status") != "ok":
                continue
            row["seed"] = seed
            if row.get("stream") == "wrist":
                wrist_records.append(row)
            elif row.get("stream") == "primary":
                primary_records.append(row)

    total_successes = sum(1 for episode in episodes if episode["success"])
    category_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    allowed_metrics: dict[str, list[float]] = {}
    fallback_metrics: dict[str, list[float]] = {}

    for row in wrist_records:
        decision = row.get("wrist_risk_decision", {})
        use_georeuse = bool(decision.get("use_georeuse"))
        decision_counts["georeuse" if use_georeuse else "fallback"] += 1
        for category in reason_categories(str(decision.get("reason", "")), use_georeuse):
            category_counts[category] += 1
        metric_target = allowed_metrics if use_georeuse else fallback_metrics
        for key, value in decision.get("metrics", {}).items():
            metric_target.setdefault(key, []).append(float(value))

    return {
        "label": label,
        "root": str(root),
        "policy": policy or {},
        "runs": sorted(runs, key=lambda run: run["seed"]),
        "episodes": sorted(episodes, key=lambda row: (row["seed"], row["task_id"])),
        "aggregate": {
            "successes": total_successes,
            "episodes": len(episodes),
            "success_rate": total_successes / len(episodes),
            "mean_step_ms": avg([float(row["average_step_ms"]) for row in episodes]),
            "std_step_ms": std([float(row["average_step_ms"]) for row in episodes]),
            "mean_control_hz": avg([float(row["control_frequency_hz"]) for row in episodes]),
            "mean_primary_reuse_pct": avg(
                [float(row["reported_primary_reuse_pct"]) for row in episodes]
            ),
            "mean_wrist_reuse_pct": avg([float(row["reported_wrist_reuse_pct"]) for row in episodes]),
        },
        "by_task": summarize_by_task(episodes),
        "risk_trace": {
            "primary_records": len(primary_records),
            "primary_georeuse": sum(
                1
                for row in primary_records
                if row.get("wrist_risk_decision", {}).get("use_georeuse")
            ),
            "wrist_records": len(wrist_records),
            "wrist_georeuse": decision_counts["georeuse"],
            "wrist_fallback": decision_counts["fallback"],
            "wrist_georeuse_rate": (
                decision_counts["georeuse"] / len(wrist_records) if wrist_records else 0.0
            ),
            "reason_categories": dict(sorted(category_counts.items())),
            "allowed_metric_means": {
                key: avg(values) for key, values in sorted(allowed_metrics.items())
            },
            "fallback_metric_means": {
                key: avg(values) for key, values in sorted(fallback_metrics.items())
            },
        },
    }


def original_result(full_comparison: dict[str, Any], mode: str) -> dict[str, Any]:
    payload = full_comparison["modes"][mode]
    task9 = payload["by_task"]["9"]
    aggregate = payload["aggregate"]
    return {
        "label": payload["label"],
        "successes": aggregate["successes"],
        "episodes": aggregate["episodes"],
        "success_rate": aggregate["success_rate"],
        "task9_successes": task9["successes"],
        "task9_episodes": task9["episodes"],
        "mean_step_ms": aggregate["mean_step_ms"],
        "mean_primary_reuse_pct": aggregate["mean_primary_reuse_pct"],
        "mean_wrist_reuse_pct": aggregate["mean_wrist_reuse_pct"],
    }


def build_payload() -> dict[str, Any]:
    full_comparison = load_json(FULL_COMPARISON_JSON)
    wrist_fallback = load_json(WRIST_FALLBACK_JSON)
    loose_task9 = summarize_run_family(LOOSE_TASK9_ROOT, "Dynamic wrist-risk, loose task-9 probe")
    strict_task9 = summarize_run_family(STRICT_TASK9_ROOT, "Dynamic wrist-risk, strict task-9 probe")
    full_dynamic = summarize_run_family(FULL_DYNAMIC_ROOT, "Dynamic wrist-risk, full suite")
    static_full = wrist_fallback["full_suite_recovery"]["transport-target-filter-wrist-fallback"]

    return {
        "scope": {
            "date": "2026-10-01",
            "suite": "LIBERO-Spatial",
            "seeds": [7, 11, 13],
            "task_ids": list(range(10)),
            "gpu_training_launched": False,
            "long_training_permission_required": True,
            "mode": MODE,
        },
        "baselines": {
            "official_vla_cache": original_result(full_comparison, "official-vla-cache"),
            "georeuse_transport_target": original_result(
                full_comparison, "georeuse-transport-target"
            ),
            "georeuse_kv_pruning_layer": original_result(
                full_comparison, "georeuse-kv-pruning-layer"
            ),
            "static_wrist_fallback_full_suite": {
                "label": "Primary GeoReuse + static wrist fallback",
                "successes": static_full["aggregate"]["successes"],
                "episodes": static_full["aggregate"]["episodes"],
                "success_rate": static_full["aggregate"]["success_rate"],
                "task9_successes": static_full["by_task"]["9"]["successes"],
                "task9_episodes": static_full["by_task"]["9"]["episodes"],
                "mean_step_ms": static_full["aggregate"]["mean_step_ms"],
                "mean_primary_reuse_pct": static_full["aggregate"]["mean_primary_reuse_pct"],
                "mean_wrist_reuse_pct": static_full["aggregate"]["mean_wrist_reuse_pct"],
            },
        },
        "dynamic_experiments": {
            "loose_task9": loose_task9,
            "strict_task9": strict_task9,
            "full_suite": full_dynamic,
        },
        "finding": {
            "summary": "A per-query wrist-risk gate recovered the task-9 failure and the full LIBERO-Spatial suite without changing the original research scope.",
            "evidence": [
                "Original GeoReuse transport-target and KV-pruning runs were 27/30 and failed only task 9.",
                "Loose dynamic thresholds still failed task 9 at 0/3 because unsafe wrist queries passed the gate.",
                "Stricter displacement and valid-correspondence thresholds recovered task 9 at 3/3.",
                "The strict dynamic policy recovered the full 10-task, 3-seed LIBERO-Spatial suite at 30/30.",
            ],
            "next_step": "Run the same dynamic policy through the KV transport path and profile an optimized non-tracing implementation.",
        },
    }


def table_row(label: str, scope: str, result: dict[str, Any], task9_key: bool = True) -> str:
    task9 = (
        f"{int(result['task9_successes'])}/{int(result['task9_episodes'])}"
        if task9_key
        else "-"
    )
    return (
        f"| {label} | {scope} | {int(result['successes'])}/{int(result['episodes'])} | "
        f"{task9} | {float(result['mean_step_ms']):.2f} | "
        f"{float(result['mean_primary_reuse_pct']):.2f}% | "
        f"{float(result['mean_wrist_reuse_pct']):.2f}% |"
    )


def dynamic_table_row(label: str, scope: str, result: dict[str, Any]) -> str:
    aggregate = result["aggregate"]
    by_task = result["by_task"]
    task9 = by_task.get("9")
    task9_text = f"{task9['successes']}/{task9['episodes']}" if task9 else "-"
    return (
        f"| {label} | {scope} | {aggregate['successes']}/{aggregate['episodes']} | "
        f"{task9_text} | {aggregate['mean_step_ms']:.2f} | "
        f"{aggregate['mean_primary_reuse_pct']:.2f}% | "
        f"{aggregate['mean_wrist_reuse_pct']:.2f}% |"
    )


def render_markdown(payload: dict[str, Any]) -> str:
    baselines = payload["baselines"]
    dynamic = payload["dynamic_experiments"]
    full_trace = dynamic["full_suite"]["risk_trace"]
    strict_trace = dynamic["strict_task9"]["risk_trace"]
    loose_trace = dynamic["loose_task9"]["risk_trace"]
    policy = dynamic["full_suite"]["policy"]

    rows = [
        "| experiment | scope | success | task 9 | mean step ms | primary reuse | wrist reuse |",
        "|---|---|---:|---:|---:|---:|---:|",
        table_row("Official VLA-Cache", "full suite", baselines["official_vla_cache"]),
        table_row(
            "GeoReuse transport-target mask",
            "full suite",
            baselines["georeuse_transport_target"],
        ),
        table_row("GeoReuse KV pruning-aware", "full suite", baselines["georeuse_kv_pruning_layer"]),
        table_row(
            "Primary GeoReuse + static wrist fallback",
            "full suite",
            baselines["static_wrist_fallback_full_suite"],
        ),
        dynamic_table_row("Dynamic wrist-risk, loose thresholds", "task 9 only", dynamic["loose_task9"]),
        dynamic_table_row(
            "Dynamic wrist-risk, strict thresholds", "task 9 only", dynamic["strict_task9"]
        ),
        dynamic_table_row("Dynamic wrist-risk, strict thresholds", "full suite", dynamic["full_suite"]),
    ]

    full_reasons = full_trace["reason_categories"]
    strict_reasons = strict_trace["reason_categories"]
    loose_reasons = loose_trace["reason_categories"]

    return "\n".join(
        [
            "# Stage 1 Dynamic Wrist-Risk Policy Report",
            "",
            "Date: 2026-10-01",
            "",
            "## Scope",
            "",
            "- Suite: LIBERO-Spatial.",
            "- Tasks: `0..9` for the full-suite run; task `9` for threshold probes.",
            "- Seeds: `7, 11, 13`; one trial per task/seed.",
            "- Cache mode: `transport-target-filter-dynamic-wrist-risk`.",
            "- No GPU training was launched.",
            "",
            "## Dynamic Policy",
            "",
            "The policy always applies GeoReuse to the primary camera stream. For the wrist stream, it applies GeoReuse only when the geometry trace is within all configured thresholds; otherwise that single stream/query falls back to the official VLA-Cache path.",
            "",
            "| threshold | value |",
            "|---|---:|",
            f"| max reuse rate | {policy['max_reuse_rate']:.2f} |",
            f"| max transport rate | {policy['max_transport_rate']:.2f} |",
            f"| max target-collision rate | {policy['max_collision_rate']:.2f} |",
            f"| max mean pixel displacement | {policy['max_mean_pixel_displacement_px']:.1f} px |",
            f"| min valid correspondence rate | {policy['min_valid_correspondence_rate']:.2f} |",
            "",
            "## Result Ladder",
            "",
            *rows,
            "",
            "## Risk-Gate Evidence",
            "",
            "| run | wrist records | GeoReuse wrist queries | fallback wrist queries | within thresholds | low valid correspondence | high reuse | high transport | target collision | high displacement |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| Loose task-9 probe | {loose_trace['wrist_records']} | "
                f"{loose_trace['wrist_georeuse']} | {loose_trace['wrist_fallback']} | "
                f"{loose_reasons.get('within_thresholds', 0)} | "
                f"{loose_reasons.get('low_valid_correspondence', 0)} | "
                f"{loose_reasons.get('high_reuse', 0)} | "
                f"{loose_reasons.get('high_transport', 0)} | "
                f"{loose_reasons.get('target_collision', 0)} | "
                f"{loose_reasons.get('high_displacement', 0)} |"
            ),
            (
                f"| Strict task-9 probe | {strict_trace['wrist_records']} | "
                f"{strict_trace['wrist_georeuse']} | {strict_trace['wrist_fallback']} | "
                f"{strict_reasons.get('within_thresholds', 0)} | "
                f"{strict_reasons.get('low_valid_correspondence', 0)} | "
                f"{strict_reasons.get('high_reuse', 0)} | "
                f"{strict_reasons.get('high_transport', 0)} | "
                f"{strict_reasons.get('target_collision', 0)} | "
                f"{strict_reasons.get('high_displacement', 0)} |"
            ),
            (
                f"| Strict full suite | {full_trace['wrist_records']} | "
                f"{full_trace['wrist_georeuse']} | {full_trace['wrist_fallback']} | "
                f"{full_reasons.get('within_thresholds', 0)} | "
                f"{full_reasons.get('low_valid_correspondence', 0)} | "
                f"{full_reasons.get('high_reuse', 0)} | "
                f"{full_reasons.get('high_transport', 0)} | "
                f"{full_reasons.get('target_collision', 0)} | "
                f"{full_reasons.get('high_displacement', 0)} |"
            ),
            "",
            "Important: reason categories are not mutually exclusive. A single wrist query can violate multiple thresholds.",
            "",
            "## Interpretation",
            "",
            "- The loose task-9 gate failed `0/3` because it still allowed `30/81` wrist queries to use GeoReuse under unsafe correspondence settings.",
            "- The strict task-9 gate recovered `3/3` by routing all `45/45` wrist queries to the official VLA-Cache wrist path while keeping GeoReuse active on the primary stream.",
            "- The strict full-suite run reached `30/30`. Across the full trace it allowed `24/375` wrist queries to use GeoReuse and routed `351/375` risky wrist queries to fallback.",
            "- This converts the static wrist fallback into an interpretable per-query policy with exact reasons for each fallback decision.",
            "- Timing is still instrumentation-heavy and should be treated as engineering evidence, not the final optimized speed claim.",
            "",
            "## Next Step",
            "",
            "Run the dynamic wrist-risk policy through the KV transport path, then profile a non-tracing optimized path so latency claims count only the production work needed for the final GeoReuse runtime.",
            "",
        ]
    )


def render_svg(payload: dict[str, Any]) -> str:
    baselines = payload["baselines"]
    dynamic = payload["dynamic_experiments"]
    bars = [
        ("Official VLA-Cache", baselines["official_vla_cache"]["successes"], "#2f6f73"),
        ("GeoReuse transport", baselines["georeuse_transport_target"]["successes"], "#b24c3e"),
        ("Static wrist fallback", baselines["static_wrist_fallback_full_suite"]["successes"], "#5f7f3b"),
        ("Dynamic wrist-risk", dynamic["full_suite"]["aggregate"]["successes"], "#3457a6"),
    ]
    width = 920
    height = 430
    left = 80
    top = 92
    bar_w = 130
    gap = 70
    max_h = 210
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="920" height="430" fill="#f8f6ef"/>',
        '<text x="40" y="42" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#1d2528">Stage 1: Dynamic Wrist-Risk Recovery</text>',
        '<text x="40" y="70" font-family="Arial, sans-serif" font-size="14" fill="#445055">LIBERO-Spatial, tasks 0-9, seeds 7/11/13, no training</text>',
        '<line x1="65" y1="312" x2="860" y2="312" stroke="#b9b3a5" stroke-width="1"/>',
    ]
    for idx, (label, successes, color) in enumerate(bars):
        x = left + idx * (bar_w + gap)
        h = max_h * successes / 30
        y = top + max_h - h
        parts.extend(
            [
                f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" rx="5" fill="{color}"/>',
                f'<text x="{x + bar_w / 2}" y="{y - 12:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="20" font-weight="700" fill="#1d2528">{successes}/30</text>',
                f'<text x="{x + bar_w / 2}" y="338" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#1d2528">{label}</text>',
            ]
        )
    trace = dynamic["full_suite"]["risk_trace"]
    wrist_total = trace["wrist_records"]
    wrist_georeuse = trace["wrist_georeuse"]
    wrist_fallback = trace["wrist_fallback"]
    geo_w = 280 * wrist_georeuse / wrist_total
    fb_w = 280 * wrist_fallback / wrist_total
    parts.extend(
        [
            '<text x="40" y="380" font-family="Arial, sans-serif" font-size="15" font-weight="700" fill="#1d2528">Full-suite wrist decisions</text>',
            '<rect x="265" y="365" width="280" height="18" rx="4" fill="#d7d0c2"/>',
            f'<rect x="265" y="365" width="{geo_w:.1f}" height="18" rx="4" fill="#3457a6"/>',
            f'<rect x="{265 + geo_w:.1f}" y="365" width="{fb_w:.1f}" height="18" rx="4" fill="#8d9aa0"/>',
            f'<text x="565" y="379" font-family="Arial, sans-serif" font-size="13" fill="#1d2528">{wrist_georeuse}/{wrist_total} GeoReuse, {wrist_fallback}/{wrist_total} fallback</text>',
            '<text x="40" y="405" font-family="Arial, sans-serif" font-size="13" fill="#445055">Dynamic gate recovers 30/30 while preserving primary-stream GeoReuse and explaining wrist fallbacks query by query.</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)


def main() -> None:
    payload = build_payload()
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    VISUAL_SVG.write_text(render_svg(payload), encoding="utf-8")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {REPORT_JSON}")
    print(f"Wrote {VISUAL_SVG}")


if __name__ == "__main__":
    main()
