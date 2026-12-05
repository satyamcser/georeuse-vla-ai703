#!/usr/bin/env python3
"""Generate the Stage 1 GeoReuse runtime-mask comparison report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_RUN = ROOT / (
    "artifacts/remote/stage1-same-frame-geometry-trace/"
    "with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe"
)
GEOREUSE_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-runtime-mask/"
    "with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930"
)

REPORT_MD = ROOT / "analysis/stage1_georeuse_runtime_mask_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_georeuse_runtime_mask_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_georeuse_runtime_mask_20260930.svg"

STDOUT_METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def parse_stdout_metrics(run_dir: Path) -> dict[str, float]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    matches = list(STDOUT_METRIC_RE.finditer(text))
    if not matches:
        raise ValueError(f"Could not parse stdout metrics from {run_dir / 'stdout.log'}")
    match = matches[-1]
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


def aggregate_geometry_trace(run_dir: Path) -> dict[str, dict[str, float]]:
    rows = load_jsonl(run_dir / "vla_cache_same_frame_geometry_trace.jsonl")
    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "ok":
            by_stream[row["stream"]].append(row)

    result: dict[str, dict[str, float]] = {}
    for stream, stream_rows in sorted(by_stream.items()):
        joins = [row["geometry_join_summary"] for row in stream_rows]
        corr = [row["correspondence_summary"] for row in stream_rows]
        result[stream] = {
            "call_count": float(len(stream_rows)),
            "mean_post_attention_candidate_count": mean(joins, "post_attention_candidate_count"),
            "mean_same_token_reuse_count": mean(joins, "same_token_reuse_count"),
            "mean_transported_token_count": mean(joins, "transported_token_count"),
            "mean_recompute_count": mean(joins, "recompute_count"),
            "mean_reuse_rate_if_transport_supported": mean(joins, "reuse_rate"),
            "mean_transport_rate": mean(joins, "transport_rate"),
            "mean_recompute_rate": mean(joins, "recompute_rate"),
            "mean_valid_correspondence_rate": mean(corr, "valid_correspondence_rate"),
            "mean_moved_token_rate": mean(corr, "moved_token_rate"),
        }
    return result


def build_payload() -> dict[str, Any]:
    official_summary = load_subset_summary(OFFICIAL_RUN)
    georeuse_summary = load_subset_summary(GEOREUSE_RUN)
    return {
        "method_note": (
            "Runtime intervention: official VLA-Cache post-attention reusable-token ids are "
            "filtered by same-frame calibrated geometry. Only SAME_TOKEN_REUSE decisions are "
            "passed into the OpenVLA-OFT cache path. Transport candidates are traced but not "
            "yet injected as transported KV/cache entries."
        ),
        "official_vla_cache": {
            "run_dir": str(OFFICIAL_RUN),
            "summary": {
                "success_rate": official_summary["success_rate"],
                "total_successes": official_summary["total_successes"],
                "total_episodes": official_summary["total_episodes"],
                "task_ids": official_summary["task_ids"],
                "seed": official_summary["config"]["seed"],
            },
            "stdout_metrics": parse_stdout_metrics(OFFICIAL_RUN),
            "geometry_trace": aggregate_geometry_trace(OFFICIAL_RUN),
        },
        "georeuse_same_token_filter": {
            "run_dir": str(GEOREUSE_RUN),
            "summary": {
                "success_rate": georeuse_summary["success_rate"],
                "total_successes": georeuse_summary["total_successes"],
                "total_episodes": georeuse_summary["total_episodes"],
                "task_ids": georeuse_summary["task_ids"],
                "seed": georeuse_summary["config"]["seed"],
                "georeuse_cache_mode": georeuse_summary["georeuse_cache_mode"],
            },
            "stdout_metrics": parse_stdout_metrics(GEOREUSE_RUN),
            "geometry_trace": aggregate_geometry_trace(GEOREUSE_RUN),
        },
    }


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    official = payload["official_vla_cache"]
    georeuse = payload["georeuse_same_token_filter"]
    official_metrics = official["stdout_metrics"]
    georeuse_metrics = georeuse["stdout_metrics"]
    official_summary = official["summary"]
    georeuse_summary = georeuse["summary"]

    lines = [
        "# Stage 1 Runtime: GeoReuse Same-Token Cache Filter",
        "",
        "This report records the first GeoReuse runtime intervention inside the OpenVLA-OFT / VLA-Cache path.",
        "",
        "The intervention is intentionally conservative: after official VLA-Cache selects post-attention reusable tokens, calibrated same-frame geometry filters that list and allows only `SAME_TOKEN_REUSE` tokens through. Wrist-stream transport candidates are traced, but transported KV/cache injection is not enabled yet.",
        "",
        "Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.",
        "",
        "## End-to-End Smoke Comparison",
        "",
        "| method | success | avg step ms | control Hz | primary reuse reported | wrist reuse reported |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| official VLA-Cache | {official_summary['total_successes']}/{official_summary['total_episodes']} | "
            f"{official_metrics['average_step_ms']:.2f} | "
            f"{official_metrics['control_frequency_hz']:.2f} | "
            f"{official_metrics['reported_primary_reuse_pct']:.2f}% | "
            f"{official_metrics['reported_wrist_reuse_pct']:.2f}% |"
        ),
        (
            f"| GeoReuse same-token filter | {georeuse_summary['total_successes']}/{georeuse_summary['total_episodes']} | "
            f"{georeuse_metrics['average_step_ms']:.2f} | "
            f"{georeuse_metrics['control_frequency_hz']:.2f} | "
            f"{georeuse_metrics['reported_primary_reuse_pct']:.2f}% | "
            f"{georeuse_metrics['reported_wrist_reuse_pct']:.2f}% |"
        ),
        "",
        "Timing is smoke-level only: the two one-trial runs prove the runtime bridge works, but they are not enough for a final speedup claim.",
        "",
        "## Geometry Trace During GeoReuse Runtime",
        "",
        "| stream | calls | post-attention candidates | same-token kept | transport candidates traced | recompute | same-token-safe reuse_% | transport demand_% | recompute_% | moved token_% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for stream in ["primary", "wrist"]:
        row = georeuse["geometry_trace"][stream]
        lines.append(
            f"| {stream} | "
            f"{row['call_count']:.0f} | "
            f"{row['mean_post_attention_candidate_count']:.2f} | "
            f"{row['mean_same_token_reuse_count']:.2f} | "
            f"{row['mean_transported_token_count']:.2f} | "
            f"{row['mean_recompute_count']:.2f} | "
            f"{100 * (row['mean_same_token_reuse_count'] / row['mean_post_attention_candidate_count']):.2f}% | "
            f"{100 * row['mean_transport_rate']:.2f}% | "
            f"{100 * row['mean_recompute_rate']:.2f}% | "
            f"{100 * row['mean_moved_token_rate']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- The runtime bridge is real: the filtered token ids are what enter `self.config.reusable_patches` in the OpenVLA-OFT cache path.",
            "- Primary reuse remains close to official VLA-Cache because primary same-frame geometry is mostly same-token stable.",
            "- Wrist reuse drops from `32.60%` in official VLA-Cache to `0.75%` under the same-token GeoReuse filter, which is exactly the conservative behavior expected before transported KV/cache injection exists.",
            "- The trace still shows substantial wrist transport opportunity: in the GeoReuse-filtered run, wrist has `39.00` transported candidates per cached query on average, but those are not reused yet.",
            "- Next Stage 1 work is transported-cache injection, so wrist candidates that geometry moves to new token positions can become useful speedup instead of being conservatively recomputed.",
            "",
            "## Artifacts",
            "",
            f"- official run: `{OFFICIAL_RUN.relative_to(ROOT)}`",
            f"- GeoReuse run: `{GEOREUSE_RUN.relative_to(ROOT)}`",
            f"- machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
            f"- visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(payload: dict[str, Any]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    official_metrics = payload["official_vla_cache"]["stdout_metrics"]
    georeuse_metrics = payload["georeuse_same_token_filter"]["stdout_metrics"]
    georeuse_trace = payload["georeuse_same_token_filter"]["geometry_trace"]

    width, height = 1080, 620
    axis_y = 318
    max_bar = 210
    bars: list[str] = []

    reuse_values = [
        ("Official primary", official_metrics["reported_primary_reuse_pct"], "#64748b", 115),
        ("GeoReuse primary", georeuse_metrics["reported_primary_reuse_pct"], "#16a34a", 245),
        ("Official wrist", official_metrics["reported_wrist_reuse_pct"], "#64748b", 415),
        ("GeoReuse wrist", georeuse_metrics["reported_wrist_reuse_pct"], "#16a34a", 545),
    ]
    for label, pct, color, x in reuse_values:
        h = max_bar * pct / 40.0
        y = axis_y - h
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="80" height="{h:.1f}" fill="{color}"/>')
        bars.append(f'<text x="{x + 40}" y="{y - 8:.1f}" text-anchor="middle" class="small">{pct:.1f}%</text>')
        bars.append(f'<text x="{x + 40}" y="342" text-anchor="middle" class="tiny">{label}</text>')

    split_x = 735
    split_w = 240
    split_parts = [
        ("same-token", georeuse_trace["wrist"]["mean_same_token_reuse_count"], "#16a34a"),
        ("transport traced", georeuse_trace["wrist"]["mean_transported_token_count"], "#2563eb"),
        ("recompute", georeuse_trace["wrist"]["mean_recompute_count"], "#dc2626"),
    ]
    total = georeuse_trace["wrist"]["mean_post_attention_candidate_count"]
    current_x = split_x
    split_rects: list[str] = []
    for label, value, color in split_parts:
        w = split_w * value / total
        split_rects.append(f'<rect x="{current_x:.1f}" y="456" width="{w:.1f}" height="46" fill="{color}"/>')
        split_rects.append(
            f'<text x="{current_x + w / 2:.1f}" y="520" text-anchor="middle" class="tiny">{label}</text>'
        )
        current_x += w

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
  <text x="40" y="48" class="title">GeoReuse Runtime Same-Token Filter</text>
  <text x="40" y="78" class="note">First OpenVLA-OFT runtime intervention: geometry-safe same-token candidates are applied, transported wrist candidates are traced for the next bridge.</text>
  <rect x="78" y="112" width="620" height="255" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="100" y="140" class="label">Reported reusable-token ratio</text>
  <line x1="95" y1="{axis_y}" x2="665" y2="{axis_y}" class="axis"/>
  {''.join(bars)}
  <rect x="728" y="112" width="300" height="255" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="750" y="140" class="label">Smoke outcome</text>
  <text x="750" y="178" class="small">Official VLA-Cache: 1/1 success</text>
  <text x="750" y="206" class="small">GeoReuse filter: 1/1 success</text>
  <text x="750" y="244" class="small">Primary reuse: 31.71% to 29.97%</text>
  <text x="750" y="272" class="small">Wrist reuse: 32.60% to 0.75%</text>
  <text x="750" y="310" class="note">Timing is not a final speed claim.</text>
  <rect x="78" y="404" width="950" height="156" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="100" y="434" class="label">GeoReuse wrist trace while runtime filter is active</text>
  {''.join(split_rects)}
  <text x="100" y="482" class="note">Mean post-attention wrist candidates/query: {total:.1f}</text>
  <text x="100" y="512" class="note">Transport is the next implementation target: traced, not yet reused.</text>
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
