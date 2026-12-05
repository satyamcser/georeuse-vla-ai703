#!/usr/bin/env python3
"""Generate the Stage 1 GeoReuse KV-transport runtime report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "official_vla_cache": ROOT
    / "artifacts/remote/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe",
    "same_token_filter": ROOT
    / "artifacts/remote/stage1-georeuse-runtime-mask/with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930",
    "transport_target_filter": ROOT
    / "artifacts/remote/stage1-georeuse-transport-target-filter/with-georeuse-transport-target-filter-tasks-0-trials-1-seed-7-20260930",
    "kv_transport_target_filter": ROOT
    / "artifacts/remote/stage1-georeuse-kv-transport-target-filter/with-georeuse-kv-transport-target-filter-tasks-0-trials-1-seed-7-20260930",
}

REPORT_MD = ROOT / "analysis/stage1_georeuse_kv_transport_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_georeuse_kv_transport_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_georeuse_kv_transport_20260930.svg"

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


def load_subset_summary(run_dir: Path) -> dict[str, Any]:
    matches = sorted((run_dir / "logs").glob("*subset-summary.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one subset summary in {run_dir / 'logs'}, found {len(matches)}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def aggregate_geometry_trace(run_dir: Path) -> dict[str, dict[str, float]]:
    rows = load_jsonl(run_dir / "vla_cache_same_frame_geometry_trace.jsonl")
    result: dict[str, dict[str, float]] = {}
    for stream in ["primary", "wrist"]:
        stream_rows = [row for row in rows if row.get("status") == "ok" and row["stream"] == stream]
        joins = [row["geometry_join_summary"] for row in stream_rows]
        corr = [row["correspondence_summary"] for row in stream_rows]
        result[stream] = {
            "call_count": float(len(stream_rows)),
            "mean_post_attention_candidate_count": mean(joins, "post_attention_candidate_count"),
            "mean_same_token_reuse_count": mean(joins, "same_token_reuse_count"),
            "mean_transported_token_count": mean(joins, "transported_token_count"),
            "mean_recompute_count": mean(joins, "recompute_count"),
            "mean_moved_token_rate": mean(corr, "moved_token_rate"),
        }
    return result


def aggregate_kv_trace(run_dir: Path) -> dict[str, float]:
    rows = load_jsonl(run_dir / "vla_cache_kv_transport_trace.jsonl")
    summaries = [row["transport_summary"] for row in rows]
    return {
        "record_count": float(len(rows)),
        "mean_requested_move_count": mean(rows, "move_count"),
        "mean_applied_move_count": mean(summaries, "applied_move_count"),
        "min_applied_move_count": float(min(row["applied_move_count"] for row in summaries)),
        "max_applied_move_count": float(max(row["applied_move_count"] for row in summaries)),
        "layer_count": float(summaries[0]["layer_count"]) if summaries else 0.0,
        "sequence_length": float(summaries[0]["sequence_length"]) if summaries else 0.0,
    }


def build_payload() -> dict[str, Any]:
    payload = {
        "method_note": (
            "KV-transport target filtering mutates the previous-frame DynamicCache before the "
            "OpenVLA-OFT forward pass, copying source-token K/V states into geometry target-token "
            "slots across all Llama layers. It then uses the target-position pruning mask."
        ),
        "runs": {},
    }
    for name, run_dir in RUNS.items():
        summary = load_subset_summary(run_dir)
        payload["runs"][name] = {
            "run_dir": str(run_dir),
            "summary": {
                "success_rate": summary["success_rate"],
                "total_successes": summary["total_successes"],
                "total_episodes": summary["total_episodes"],
                "georeuse_cache_mode": summary.get("georeuse_cache_mode", "off"),
            },
            "stdout_metrics": parse_stdout_metrics(run_dir),
            "geometry_trace": aggregate_geometry_trace(run_dir),
        }
    payload["runs"]["kv_transport_target_filter"]["kv_transport_trace"] = aggregate_kv_trace(
        RUNS["kv_transport_target_filter"]
    )
    return payload


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    labels = {
        "official_vla_cache": "official VLA-Cache",
        "same_token_filter": "GeoReuse same-token filter",
        "transport_target_filter": "GeoReuse transport-target filter",
        "kv_transport_target_filter": "GeoReuse KV-transport target filter",
    }
    lines = [
        "# Stage 1 Runtime: GeoReuse KV Transport",
        "",
        "This report records the first runtime that moves previous-frame cached K/V states according to geometry before OpenVLA-OFT reuses them.",
        "",
        "Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.",
        "",
        "## Smoke Comparison",
        "",
        "| method | success | avg step ms | control Hz | primary reuse reported | wrist reuse reported |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in labels.items():
        row = payload["runs"][key]
        summary = row["summary"]
        metrics = row["stdout_metrics"]
        lines.append(
            f"| {label} | {summary['total_successes']}/{summary['total_episodes']} | "
            f"{metrics['average_step_ms']:.2f} | {metrics['control_frequency_hz']:.2f} | "
            f"{metrics['reported_primary_reuse_pct']:.2f}% | {metrics['reported_wrist_reuse_pct']:.2f}% |"
        )

    kv = payload["runs"]["kv_transport_target_filter"]
    trace = kv["geometry_trace"]
    kv_trace = kv["kv_transport_trace"]
    lines.extend(
        [
            "",
            "The KV-transport smoke preserves task success and applies real cache movement, but the naïve Python-side implementation is slow. Treat timing here as overhead diagnosis, not final performance.",
            "",
            "## KV Transport Accounting",
            "",
            "| stream | calls | post-attention candidates | same-token candidates | geometry transport candidates | recompute candidates | moved token_% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stream in ["primary", "wrist"]:
        row = trace[stream]
        lines.append(
            f"| {stream} | {row['call_count']:.0f} | "
            f"{row['mean_post_attention_candidate_count']:.2f} | "
            f"{row['mean_same_token_reuse_count']:.2f} | "
            f"{row['mean_transported_token_count']:.2f} | "
            f"{row['mean_recompute_count']:.2f} | "
            f"{100 * row['mean_moved_token_rate']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "| KV trace records | mean requested moves | mean applied moves | min applied | max applied | layers touched | cache seq length |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| {kv_trace['record_count']:.0f} | {kv_trace['mean_requested_move_count']:.2f} | "
                f"{kv_trace['mean_applied_move_count']:.2f} | {kv_trace['min_applied_move_count']:.0f} | "
                f"{kv_trace['max_applied_move_count']:.0f} | {kv_trace['layer_count']:.0f} | "
                f"{kv_trace['sequence_length']:.0f} |"
            ),
            "",
            "## Reading",
            "",
            "- This is the first true cache-state transport run: previous-frame K/V states are copied from source token slots to target token slots across `32` layers before reuse.",
            "- The run keeps `1/1` task success and reports wrist reuse `11.21%`, slightly above the transport-target mask-only bridge at `10.65%`.",
            "- The average step time rises to `833.14 ms` because the current implementation does duplicate CPU/Python selection work and many layer-wise tensor copies. This is an optimization target, not a final systems result.",
            "- Next work is to fuse selection/transport with the existing VLA-Cache path and reduce overhead before scaling experiments.",
            "",
            "## Artifacts",
            "",
            f"- KV run: `{RUNS['kv_transport_target_filter'].relative_to(ROOT)}`",
            f"- machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
            f"- visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(payload: dict[str, Any]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    runs = payload["runs"]
    values = [
        ("Official", runs["official_vla_cache"]["stdout_metrics"]["reported_wrist_reuse_pct"], "#64748b"),
        ("Same-token", runs["same_token_filter"]["stdout_metrics"]["reported_wrist_reuse_pct"], "#16a34a"),
        ("Target mask", runs["transport_target_filter"]["stdout_metrics"]["reported_wrist_reuse_pct"], "#2563eb"),
        ("KV transport", runs["kv_transport_target_filter"]["stdout_metrics"]["reported_wrist_reuse_pct"], "#7c3aed"),
    ]
    kv_trace = runs["kv_transport_target_filter"]["kv_transport_trace"]
    width, height = 1080, 620
    axis_y = 332
    bars = []
    for idx, (label, pct, color) in enumerate(values):
        x = 98 + idx * 135
        h = 220 * pct / 40.0
        y = axis_y - h
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="82" height="{h:.1f}" fill="{color}"/>')
        bars.append(f'<text x="{x + 41}" y="{y - 8:.1f}" text-anchor="middle" class="small">{pct:.2f}%</text>')
        bars.append(f'<text x="{x + 41}" y="358" text-anchor="middle" class="tiny">{label}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 24px sans-serif; fill: #18212f; }}
    .label {{ font: 700 15px sans-serif; fill: #18212f; }}
    .small {{ font: 12px sans-serif; fill: #314158; }}
    .tiny {{ font: 11px sans-serif; fill: #475569; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #94a3b8; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">GeoReuse KV Transport Runtime</text>
  <text x="40" y="78" class="note">First run that copies previous-frame K/V states from geometry source tokens into target token slots.</text>
  <rect x="76" y="118" width="565" height="270" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="98" y="148" class="label">Reported wrist reuse</text>
  <line x1="92" y1="{axis_y}" x2="612" y2="{axis_y}" class="axis"/>
  {''.join(bars)}
  <rect x="672" y="118" width="356" height="270" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="696" y="148" class="label">KV movement applied</text>
  <text x="696" y="192" class="note">Trace records: {kv_trace['record_count']:.0f}</text>
  <text x="696" y="224" class="note">Mean moves/query: {kv_trace['mean_applied_move_count']:.2f}</text>
  <text x="696" y="256" class="note">Layers touched: {kv_trace['layer_count']:.0f}</text>
  <text x="696" y="288" class="note">Cache sequence length: {kv_trace['sequence_length']:.0f}</text>
  <rect x="76" y="426" width="952" height="112" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="100" y="462" class="label">Status</text>
  <text x="100" y="494" class="note">Success: 1/1. Wrist reuse: 11.21%. Current latency is overhead diagnosis, not final speed.</text>
  <text x="100" y="522" class="note">Next: fuse selection and cache movement to remove duplicate Python work and reduce layer-copy overhead.</text>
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
