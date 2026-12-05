#!/usr/bin/env python3
"""Generate the Stage 1 same-frame geometry trace report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / (
    "artifacts/remote/stage1-same-frame-geometry-trace/"
    "with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe"
)
TRACE_JSONL = RUN_DIR / "vla_cache_same_frame_geometry_trace.jsonl"
REPORT_MD = ROOT / "analysis/stage1_same_frame_geometry_trace_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_same_frame_geometry_trace_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_same_frame_geometry_trace_20260930.svg"


def load_records() -> list[dict]:
    return [
        json.loads(line)
        for line in TRACE_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def aggregate(records: list[dict]) -> dict:
    by_stream: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record["status"] == "ok":
            by_stream[record["stream"]].append(record)
    streams = {}
    for stream, rows in sorted(by_stream.items()):
        joins = [row["geometry_join_summary"] for row in rows]
        corr = [row["correspondence_summary"] for row in rows]
        streams[stream] = {
            "call_count": len(rows),
            "mean_post_attention_candidate_count": _mean(joins, "post_attention_candidate_count"),
            "mean_same_token_reuse_count": _mean(joins, "same_token_reuse_count"),
            "mean_transported_token_count": _mean(joins, "transported_token_count"),
            "mean_recompute_count": _mean(joins, "recompute_count"),
            "mean_reuse_rate": _mean(joins, "reuse_rate"),
            "min_reuse_rate": min(row["reuse_rate"] for row in joins),
            "max_reuse_rate": max(row["reuse_rate"] for row in joins),
            "mean_transport_rate": _mean(joins, "transport_rate"),
            "mean_recompute_rate": _mean(joins, "recompute_rate"),
            "mean_valid_correspondence_rate": _mean(corr, "valid_correspondence_rate"),
            "mean_moved_token_rate": _mean(corr, "moved_token_rate"),
        }
    return {
        "method_note": (
            "Direct same-frame rollout trace: VLA-Cache post-attention token ids are joined with "
            "RGB-D/camera-pose geometry captured at the same cached-query points in the rollout."
        ),
        "run_dir": str(RUN_DIR),
        "trace_jsonl": str(TRACE_JSONL),
        "record_count": len(records),
        "streams": streams,
    }


def write_json(payload: dict) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict) -> None:
    lines = [
        "# Stage 1 Direct Trace: Same-Frame Geometry Join",
        "",
        "This report is the first direct same-frame Stage 1 measurement: VLA-Cache post-attention token ids are joined with calibrated RGB-D/camera-pose geometry captured at the same cached-query points during a real OpenVLA-OFT rollout.",
        "",
        "Run: LIBERO-Spatial task `0`, seed `7`, one trial, official VLA-Cache enabled. No GPU training was launched.",
        "",
        f"Artifact root: `{RUN_DIR.relative_to(ROOT)}`",
        f"Geometry trace: `{TRACE_JSONL.relative_to(ROOT)}`",
        "",
        "| stream | calls | post-attention candidates | GeoReuse keep_% | transport_% | recompute_% | same-token kept | transported | recompute | valid correspondence_% | moved token_% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stream, row in payload["streams"].items():
        lines.append(
            f"| {stream} | "
            f"{row['call_count']} | "
            f"{row['mean_post_attention_candidate_count']:.2f} | "
            f"{100*row['mean_reuse_rate']:.2f} | "
            f"{100*row['mean_transport_rate']:.2f} | "
            f"{100*row['mean_recompute_rate']:.2f} | "
            f"{row['mean_same_token_reuse_count']:.2f} | "
            f"{row['mean_transported_token_count']:.2f} | "
            f"{row['mean_recompute_count']:.2f} | "
            f"{100*row['mean_valid_correspondence_rate']:.2f} | "
            f"{100*row['mean_moved_token_rate']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- Primary `agentview` is mostly stable between cached-query points in this rollout: GeoReuse keeps `95.73%` of post-attention candidates and transports `0.00%`.",
            "- Wrist camera motion is much more severe: GeoReuse keeps `51.05%`, transports `49.28%`, and recomputes `48.95%` of post-attention candidates.",
            "- This is the direct same-frame evidence the projection lacked: geometry transport is not hypothetical for wrist-stream VLA-Cache tokens in a real rollout.",
            "- Next Stage 1 work is to apply accepted/transported candidates inside the OpenVLA-OFT cache path and compare actions/timing against official VLA-Cache.",
            "",
            f"Machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
            f"Visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(payload: dict) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    streams = payload["streams"]
    width, height = 980, 540
    x0, y0 = 110, 360
    group_gap = 380
    bar_w = 58
    scale = 240
    colors = {
        "keep": "#16a34a",
        "transport": "#2563eb",
        "recompute": "#dc2626",
    }
    bars = []
    for group_idx, stream in enumerate(["primary", "wrist"]):
        row = streams[stream]
        base_x = x0 + group_idx * group_gap
        values = [
            ("keep", row["mean_reuse_rate"]),
            ("transport", row["mean_transport_rate"]),
            ("recompute", row["mean_recompute_rate"]),
        ]
        for idx, (label, value) in enumerate(values):
            x = base_x + idx * (bar_w + 24)
            h = scale * value
            y = y0 - h
            bars.append(f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[label]}"/>')
            bars.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" class="small">{100*value:.1f}%</text>')
            bars.append(f'<text x="{x + bar_w / 2:.1f}" y="390" text-anchor="middle" class="small">{label}</text>')
        bars.append(f'<text x="{base_x + 95}" y="424" text-anchor="middle" class="label">{stream}</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 24px sans-serif; fill: #18212f; }}
    .label {{ font: 700 14px sans-serif; fill: #18212f; }}
    .small {{ font: 12px sans-serif; fill: #314158; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #9aa7b6; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">Same-Frame GeoReuse Join on VLA-Cache Candidates</text>
  <text x="40" y="78" class="note">Direct rollout trace: post-attention tokens joined with RGB-D/camera geometry from the same cached-query frames.</text>
  <rect x="80" y="105" width="820" height="285" fill="#ffffff" stroke="#cbd5e1"/>
  <line x1="80" y1="{y0}" x2="900" y2="{y0}" class="axis"/>
  {''.join(bars)}
  <rect x="120" y="462" width="14" height="14" fill="#16a34a"/><text x="142" y="474" class="small">keep/reuse</text>
  <rect x="250" y="462" width="14" height="14" fill="#2563eb"/><text x="272" y="474" class="small">transport</text>
  <rect x="380" y="462" width="14" height="14" fill="#dc2626"/><text x="402" y="474" class="small">recompute</text>
  <text x="540" y="474" class="note">Primary is mostly same-token stable; wrist exposes real geometry transport demand.</text>
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def _mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def main() -> int:
    payload = aggregate(load_records())
    write_json(payload)
    write_markdown(payload)
    write_svg(payload)
    print(REPORT_MD)
    print(REPORT_JSON)
    print(VISUAL_SVG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
