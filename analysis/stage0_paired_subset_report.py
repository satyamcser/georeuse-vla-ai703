#!/usr/bin/env python3
"""Generate a Stage 0 pilot report from paired baseline and geometry artifacts."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE_SUMMARY = ROOT / (
    "artifacts/remote/stage0-openvla-vla-cache-paired-subset/"
    "tasks-0+1+2-seeds-7+13-trials-1-20260929T041352Z/paired_subset_summary.json"
)
GEOMETRY_ROWS = ROOT / (
    "artifacts/remote/libero-camera-motion-sweep/"
    "libero-spatial-task0-agentview-motion-sweep-20260928-v2/artifacts/rows.json"
)
REPORT_MD = ROOT / "analysis/stage0_paired_subset_vs_geometry_20260929.md"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage0_paired_subset_vs_geometry_20260929.svg"


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def load_inputs() -> tuple[list[dict], list[dict]]:
    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))["runs"]
    geometry = json.loads(GEOMETRY_ROWS.read_text(encoding="utf-8"))
    return baseline, geometry


def aggregate_baseline(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["mode"], []).append(row)
    return {
        mode: {
            "episodes": sum(int(row["total_episodes"]) for row in mode_rows),
            "successes": sum(int(row["total_successes"]) for row in mode_rows),
            "success_rate": sum(int(row["total_successes"]) for row in mode_rows)
            / sum(int(row["total_episodes"]) for row in mode_rows),
            "mean_step_ms": mean([float(row["average_time_per_step_ms"]) for row in mode_rows]),
            "mean_hz": mean([float(row["control_frequency_hz"]) for row in mode_rows]),
            "primary_reuse": mean([float(row["primary_token_reuse_percent"]) for row in mode_rows]),
            "wrist_reuse": mean([float(row["wrist_token_reuse_percent"]) for row in mode_rows]),
        }
        for mode, mode_rows in grouped.items()
    }


def write_report(baseline_rows: list[dict], geometry_rows: list[dict], aggregate: dict[str, dict]) -> None:
    lines = [
        "# Stage 0 Pilot: VLA-Cache Paired Subset vs Geometry Diagnostics",
        "",
        "This report combines the bounded OpenVLA-OFT/VLA-Cache subset with the existing LIBERO camera-motion oracle-geometry sweep. It is evidence for Stage 0 progress, not the final Stage 0 exit.",
        "",
        "## Baseline Subset",
        "",
        "- LIBERO-Spatial task ids: `0,1,2`",
        "- Seeds: `7,13`",
        "- Trials: one per task per seed",
        "- Modes: no-cache full inference and official VLA-Cache",
        "- Result: both modes reached `6/6` successes across the bounded paired subset.",
        "",
        "| mode | episodes | successes | success_rate | mean_step_ms | mean_hz | mean_primary_reuse_% | mean_wrist_reuse_% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ["without-cache", "with-cache"]:
        row = aggregate[mode]
        lines.append(
            f"| {mode} | {row['episodes']} | {row['successes']} | {row['success_rate']:.3f} | "
            f"{row['mean_step_ms']:.4f} | {row['mean_hz']:.2f} | {row['primary_reuse']:.2f} | {row['wrist_reuse']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Geometry Sweep",
            "",
            "The geometry sweep perturbs the `agentview` camera for LIBERO-Spatial task 0 and measures token-level correspondence under known 3D camera motion.",
            "",
            "| x_shift_m | valid_corr_% | image_token_retention_% | image_token_false_miss_% | geometry_recoverable_moved_token_% | mean_px_disp |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in geometry_rows:
        lines.append(
            f"| {row['camera_shift_m'][0]:.2f} | {100*row['valid_correspondence_rate']:.1f} | "
            f"{100*row['image_token_retention_rate']:.1f} | {100*row['image_token_false_miss_rate']:.1f} | "
            f"{100*row['geometry_recoverable_moved_token_rate']:.1f} | {row['mean_pixel_displacement_px']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Current Reading",
            "",
            "- Official VLA-Cache is reproducible on the bounded subset and reports about `32%` primary-token reuse and `33.5%` wrist-token reuse.",
            "- Oracle geometry shows a clear camera-motion signal: at `0.05 m` camera shift, image-token false misses reach `39.0%`, while geometry still finds valid correspondences for `39.1%` of source tokens.",
            "- The next Stage 0 step is direct paired-state comparison: run or instrument VLA-Cache behavior on the same camera-motion states used by the geometry sweep.",
            "- Timing from the bounded subset is intentionally not treated as a speedup claim because the sample is small and noisy.",
            "",
            f"Visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(aggregate: dict[str, dict], geometry_rows: list[dict]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    width, height = 980, 560
    left_x, chart_y = 70, 120
    bar_w = 70
    max_bar_h = 220
    with_cache = aggregate["with-cache"]
    without_cache = aggregate["without-cache"]

    def bar(x: int, value: float, label: str, color: str, scale: float = 100.0) -> str:
        h = max_bar_h * value / scale
        y = chart_y + max_bar_h - h
        return (
            f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{color}" rx="4"/>'
            f'<text x="{x + bar_w / 2}" y="{chart_y + max_bar_h + 24}" text-anchor="middle" class="small">{label}</text>'
            f'<text x="{x + bar_w / 2}" y="{y - 8:.1f}" text-anchor="middle" class="small">{value:.1f}</text>'
        )

    points_valid = []
    points_false = []
    gx, gy, gw, gh = 510, 120, 380, 220
    for idx, row in enumerate(geometry_rows):
        x = gx + idx * (gw / (len(geometry_rows) - 1))
        points_valid.append((x, gy + gh * (1 - row["valid_correspondence_rate"])))
        points_false.append((x, gy + gh * (1 - row["image_token_false_miss_rate"])))

    def polyline(points: list[tuple[float, float]], color: str) -> str:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        circles = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>' for x, y in points)
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>{circles}'

    shift_labels = "".join(
        f'<text x="{gx + idx * (gw / (len(geometry_rows) - 1)):.1f}" y="{gy + gh + 26}" text-anchor="middle" class="small">{row["camera_shift_m"][0]:.2f}</text>'
        for idx, row in enumerate(geometry_rows)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 24px sans-serif; fill: #18212f; }}
    .label {{ font: 600 15px sans-serif; fill: #25364d; }}
    .small {{ font: 12px sans-serif; fill: #314158; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #9aa7b6; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">Stage 0 Pilot Evidence: Baseline Reproducibility + Geometry Signal</text>
  <text x="40" y="78" class="note">Bounded subset: tasks 0,1,2; seeds 7,13; one trial per task. This is not the final Stage 0 claim.</text>

  <text x="70" y="106" class="label">OpenVLA-OFT / VLA-Cache subset</text>
  <line x1="{left_x}" y1="{chart_y + max_bar_h}" x2="430" y2="{chart_y + max_bar_h}" class="axis"/>
  {bar(95, without_cache["success_rate"] * 100, "no-cache success", "#2563eb")}
  {bar(190, with_cache["success_rate"] * 100, "cache success", "#0f766e")}
  {bar(285, with_cache["primary_reuse"], "primary reuse", "#f59e0b")}
  <text x="70" y="392" class="note">Both modes: 6/6 successes. Cache primary reuse: {with_cache["primary_reuse"]:.2f}%.</text>
  <text x="70" y="414" class="note">Mean step timing is noisy here: no speedup claim from this pilot.</text>

  <text x="{gx}" y="106" class="label">Oracle geometry under camera motion</text>
  <rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1"/>
  <line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" class="axis"/>
  <line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" class="axis"/>
  {polyline(points_valid, "#16a34a")}
  {polyline(points_false, "#dc2626")}
  {shift_labels}
  <text x="{gx + gw / 2}" y="{gy + gh + 50}" text-anchor="middle" class="small">camera x-shift (m)</text>
  <text x="{gx + 10}" y="{gy + 18}" class="small">100%</text>
  <text x="{gx + 10}" y="{gy + gh - 8}" class="small">0%</text>
  <rect x="{gx}" y="384" width="14" height="14" fill="#16a34a"/><text x="{gx + 22}" y="396" class="small">valid correspondence rate</text>
  <rect x="{gx}" y="408" width="14" height="14" fill="#dc2626"/><text x="{gx + 22}" y="420" class="small">image-token false-miss rate</text>
  <text x="{gx}" y="456" class="note">At 0.05 m shift: false misses 39.0%, valid geometry correspondences 39.1%.</text>
  <text x="{gx}" y="478" class="note">Next: instrument VLA-Cache on these same camera-motion states.</text>
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def main() -> int:
    baseline_rows, geometry_rows = load_inputs()
    aggregate = aggregate_baseline(baseline_rows)
    write_report(baseline_rows, geometry_rows, aggregate)
    write_svg(aggregate, geometry_rows)
    print(REPORT_MD)
    print(VISUAL_SVG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
