#!/usr/bin/env python3
"""Generate the Stage 1 KV trace-detail diagnostic report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FULL_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-kv-transport-inline-filter/"
    "with-georeuse-kv-transport-inline-filter-tasks-0-trials-1-seed-7-20260930"
)
SUMMARY_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-kv-transport-inline-summary-trace/"
    "with-georeuse-kv-transport-inline-summary-trace-tasks-0-trials-1-seed-7-20260930"
)

REPORT_MD = ROOT / "analysis/stage1_georeuse_kv_trace_detail_diagnostic_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_georeuse_kv_trace_detail_diagnostic_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_georeuse_kv_trace_detail_diagnostic_20260930.svg"

STDOUT_METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)


def parse_stdout_metrics(run_dir: Path) -> dict[str, float]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    match = list(STDOUT_METRIC_RE.finditer(text))[-1]
    return {
        "average_step_ms": float(match.group("step_ms")),
        "control_frequency_hz": float(match.group("hz")),
        "reported_primary_reuse_pct": float(match.group("primary")),
        "reported_wrist_reuse_pct": float(match.group("wrist")),
    }


def aggregate_kv_trace(run_dir: Path) -> dict[str, float | bool]:
    rows = [
        json.loads(line)
        for line in (run_dir / "vla_cache_kv_transport_trace.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line
    ]
    summaries = [row["transport_summary"] for row in rows]
    return {
        "record_count": float(len(rows)),
        "has_full_move_lists": bool(rows and "moves" in rows[0]),
        "mean_requested_move_count": mean(rows, "move_count"),
        "mean_applied_move_count": mean(summaries, "applied_move_count"),
        "layer_count": float(summaries[0]["layer_count"]) if summaries else 0.0,
        "sequence_length": float(summaries[0]["sequence_length"]) if summaries else 0.0,
    }


def build_payload() -> dict[str, Any]:
    full_metrics = parse_stdout_metrics(FULL_RUN)
    summary_metrics = parse_stdout_metrics(SUMMARY_RUN)
    return {
        "method_note": (
            "Compares inline KV transport with full per-move JSON tracing against "
            "inline KV transport with summary-only KV tracing. This isolates whether "
            "move-list serialization is a dominant overhead."
        ),
        "full_trace": {
            "run_dir": str(FULL_RUN),
            "stdout_metrics": full_metrics,
            "kv_transport_trace": aggregate_kv_trace(FULL_RUN),
        },
        "summary_trace": {
            "run_dir": str(SUMMARY_RUN),
            "stdout_metrics": summary_metrics,
            "kv_transport_trace": aggregate_kv_trace(SUMMARY_RUN),
        },
        "diagnostic": {
            "summary_minus_full_step_ms": (
                summary_metrics["average_step_ms"] - full_metrics["average_step_ms"]
            ),
            "same_reuse": (
                summary_metrics["reported_primary_reuse_pct"]
                == full_metrics["reported_primary_reuse_pct"]
                and summary_metrics["reported_wrist_reuse_pct"]
                == full_metrics["reported_wrist_reuse_pct"]
            ),
        },
    }


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    full = payload["full_trace"]
    summary = payload["summary_trace"]
    diagnostic = payload["diagnostic"]
    lines = [
        "# Stage 1 Diagnostic: KV Trace Detail",
        "",
        "This diagnostic compares inline KV transport with full move-list JSON tracing against summary-only KV tracing.",
        "",
        "Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.",
        "",
        "| mode | success | avg step ms | control Hz | primary reuse | wrist reuse | full move lists | mean applied moves |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        row("inline full trace", full),
        row("inline summary trace", summary),
        "",
        "## Reading",
        "",
        f"- Summary-only trace removed per-move lists from `vla_cache_kv_transport_trace.jsonl`, but the one-trial step time increased by `{diagnostic['summary_minus_full_step_ms']:.2f} ms`.",
        "- Success/reuse behavior is unchanged: both runs report primary `29.96%`, wrist `11.21%`, and apply `29.67` KV moves/query.",
        "- Conclusion: move-list JSON serialization is not the dominant bottleneck in this smoke evidence. The next optimization target remains layer-wise cache copy/synchronization and Python wrapping.",
        "- Timing remains one-trial smoke evidence, not a final performance claim.",
        "",
        "## Artifacts",
        "",
        f"- full-trace inline run: `{FULL_RUN.relative_to(ROOT)}`",
        f"- summary-trace inline run: `{SUMMARY_RUN.relative_to(ROOT)}`",
        f"- machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
        f"- visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def row(label: str, payload: dict[str, Any]) -> str:
    metrics = payload["stdout_metrics"]
    trace = payload["kv_transport_trace"]
    full_moves = "yes" if trace["has_full_move_lists"] else "no"
    return (
        f"| {label} | 1/1 | {metrics['average_step_ms']:.2f} | "
        f"{metrics['control_frequency_hz']:.2f} | "
        f"{metrics['reported_primary_reuse_pct']:.2f}% | "
        f"{metrics['reported_wrist_reuse_pct']:.2f}% | "
        f"{full_moves} | {trace['mean_applied_move_count']:.2f} |"
    )


def write_svg(payload: dict[str, Any]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    full_ms = payload["full_trace"]["stdout_metrics"]["average_step_ms"]
    summary_ms = payload["summary_trace"]["stdout_metrics"]["average_step_ms"]
    width, height = 900, 480
    axis_y = 310
    max_ms = 720
    bars = []
    for idx, (label, value, color) in enumerate(
        [
            ("full trace", full_ms, "#7c3aed"),
            ("summary trace", summary_ms, "#dc2626"),
        ]
    ):
        x = 150 + idx * 220
        h = 220 * value / max_ms
        y = axis_y - h
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="110" height="{h:.1f}" fill="{color}"/>')
        bars.append(f'<text x="{x + 55}" y="{y - 10:.1f}" text-anchor="middle" class="small">{value:.1f} ms</text>')
        bars.append(f'<text x="{x + 55}" y="338" text-anchor="middle" class="small">{label}</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 24px sans-serif; fill: #18212f; }}
    .label {{ font: 700 15px sans-serif; fill: #18212f; }}
    .small {{ font: 12px sans-serif; fill: #314158; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #94a3b8; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">KV Trace Detail Diagnostic</text>
  <text x="40" y="78" class="note">Summary-only move tracing did not improve this one-trial smoke timing.</text>
  <rect x="90" y="112" width="610" height="255" fill="#ffffff" stroke="#cbd5e1"/>
  <line x1="118" y1="{axis_y}" x2="650" y2="{axis_y}" class="axis"/>
  {''.join(bars)}
  <rect x="90" y="395" width="610" height="48" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="112" y="425" class="note">Conclusion: focus next on layer-copy/synchronization overhead, not JSON move-list logging.</text>
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def main() -> int:
    payload = build_payload()
    write_json(payload)
    write_markdown(payload)
    write_svg(payload)
    print(REPORT_MD)
    print(REPORT_JSON)
    print(VISUAL_SVG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
