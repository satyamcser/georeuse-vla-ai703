#!/usr/bin/env python3
"""Analyze VLA-Cache reuse against camera-motion geometry budgets.

This is a Stage 0 bridge analysis. It does not claim that the official
VLA-Cache run was executed on the perturbed camera states. Instead, it compares
the observed official VLA-Cache reuse rate against the geometry-derived token
budgets measured on those camera perturbations.
"""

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
REPORT_JSON = ROOT / "analysis/stage0_cache_geometry_gap_20260929.json"
REPORT_MD = ROOT / "analysis/stage0_cache_geometry_gap_20260929.md"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage0_cache_geometry_gap_20260929.svg"


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def load_observed_cache_reuse() -> dict[str, float]:
    runs = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))["runs"]
    cache_runs = [run for run in runs if run["mode"] == "with-cache"]
    if not cache_runs:
        raise ValueError("paired subset summary has no with-cache runs")
    return {
        "primary_reuse_percent": mean([float(run["primary_token_reuse_percent"]) for run in cache_runs]),
        "wrist_reuse_percent": mean([float(run["wrist_token_reuse_percent"]) for run in cache_runs]),
        "success_rate": mean([float(run["success_rate"]) for run in cache_runs]),
        "episode_count": sum(int(run["total_episodes"]) for run in cache_runs),
    }


def build_gap_rows(observed_primary_reuse_percent: float, geometry_rows: list[dict]) -> list[dict]:
    observed = observed_primary_reuse_percent / 100.0
    rows = []
    for row in geometry_rows:
        source_token_count = int(row["source_token_count"])
        same_token_rate = float(row["same_token_count"]) / source_token_count
        geometry_valid_rate = float(row["valid_correspondence_rate"])
        geometry_recoverable_rate = float(row["geometry_recoverable_moved_token_rate"])
        rows.append(
            {
                "camera_shift_x_m": float(row["camera_shift_m"][0]),
                "observed_vla_cache_primary_reuse_rate": observed,
                "same_image_token_safe_rate": same_token_rate,
                "geometry_valid_reuse_upper_bound": geometry_valid_rate,
                "geometry_recoverable_moved_token_rate": geometry_recoverable_rate,
                "image_token_false_miss_rate": float(row["image_token_false_miss_rate"]),
                "observed_minus_same_image_token_safe": observed - same_token_rate,
                "geometry_valid_minus_observed": geometry_valid_rate - observed,
                "geometry_limited_status": (
                    "observed_reuse_exceeds_same_token_safe_budget"
                    if observed > same_token_rate
                    else "observed_reuse_within_same_token_safe_budget"
                ),
            }
        )
    return rows


def write_json(cache_summary: dict[str, float], rows: list[dict]) -> None:
    payload = {
        "method_note": (
            "Observed VLA-Cache reuse is from the official OpenVLA-OFT/VLA-Cache paired subset. "
            "Geometry budgets are from a separate LIBERO camera-motion sweep on task 0. "
            "Rows are a stress projection, not a direct perturbed-frame VLA-Cache measurement."
        ),
        "observed_vla_cache": cache_summary,
        "gap_rows": rows,
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(cache_summary: dict[str, float], rows: list[dict]) -> None:
    lines = [
        "# Stage 0 Cache-Geometry Gap Analysis",
        "",
        "This bridge analysis compares the official VLA-Cache reuse rate observed in the bounded OpenVLA-OFT subset against geometry-derived reuse budgets from the LIBERO camera-motion sweep.",
        "",
        "Important limitation: this is a stress projection. VLA-Cache has not yet been instrumented on the exact perturbed camera frames. The next Stage 0 step is that direct instrumentation.",
        "",
        "## Observed Official VLA-Cache Reuse",
        "",
        f"- With-cache episodes: `{int(cache_summary['episode_count'])}`",
        f"- With-cache success rate: `{cache_summary['success_rate']:.3f}`",
        f"- Primary-token reuse: `{cache_summary['primary_reuse_percent']:.2f}%`",
        f"- Wrist-token reuse: `{cache_summary['wrist_reuse_percent']:.2f}%`",
        "",
        "Upstream metric definition inspected in VLA-Cache source: `num_static_tokens_primary / 256` and `num_static_tokens_wrist / 256`, accumulated per step.",
        "",
        "## Gap Table",
        "",
        "| camera_x_shift_m | observed_primary_reuse_% | same_image_token_safe_% | geometry_valid_upper_bound_% | geometry_recoverable_moved_token_% | image_token_false_miss_% | observed_minus_same_safe_% | status |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['camera_shift_x_m']:.2f} | "
            f"{100*row['observed_vla_cache_primary_reuse_rate']:.2f} | "
            f"{100*row['same_image_token_safe_rate']:.2f} | "
            f"{100*row['geometry_valid_reuse_upper_bound']:.2f} | "
            f"{100*row['geometry_recoverable_moved_token_rate']:.2f} | "
            f"{100*row['image_token_false_miss_rate']:.2f} | "
            f"{100*row['observed_minus_same_image_token_safe']:.2f} | "
            f"{row['geometry_limited_status']} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- At `0.03 m`, observed VLA-Cache primary reuse (`31.96%`) is below the same-image-token safe budget (`37.11%`).",
            "- At `0.05 m`, observed VLA-Cache primary reuse (`31.96%`) exceeds the same-image-token safe budget (`23.83%`) by `8.13` percentage points, while geometry still identifies `15.23%` moved-token reuse that image-token matching would miss.",
            "- This is the current quantitative reason to continue with geometry-addressed reuse rather than treating token-position VLA-Cache as sufficient under viewpoint motion.",
            "- The next direct experiment should instrument VLA-Cache on the same camera-shifted observation pairs, not only compare separate aggregate artifacts.",
            "",
            f"Machine-readable rows: `{REPORT_JSON.relative_to(ROOT)}`",
            f"Visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(rows: list[dict]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    width, height = 980, 540
    gx, gy, gw, gh = 90, 120, 800, 260

    def x_at(idx: int) -> float:
        return gx + idx * (gw / (len(rows) - 1))

    def y_at(rate: float) -> float:
        return gy + gh * (1 - rate)

    def polyline(key: str, color: str) -> str:
        points = [(x_at(i), y_at(float(row[key]))) for i, row in enumerate(rows)]
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>' for x, y in points)
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>{dots}'

    labels = "".join(
        f'<text x="{x_at(i):.1f}" y="{gy + gh + 26}" text-anchor="middle" class="small">{row["camera_shift_x_m"]:.2f}</text>'
        for i, row in enumerate(rows)
    )

    observed = rows[0]["observed_vla_cache_primary_reuse_rate"]
    observed_line_y = y_at(observed)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 24px sans-serif; fill: #18212f; }}
    .label {{ font: 600 14px sans-serif; fill: #25364d; }}
    .small {{ font: 12px sans-serif; fill: #314158; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #9aa7b6; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">Stage 0 Cache-Geometry Gap Under Camera Motion</text>
  <text x="40" y="78" class="note">Observed VLA-Cache reuse is from the official paired subset; geometry budgets are from the LIBERO camera-motion sweep.</text>
  <rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1"/>
  <line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" class="axis"/>
  <line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" class="axis"/>
  <line x1="{gx}" y1="{observed_line_y:.1f}" x2="{gx + gw}" y2="{observed_line_y:.1f}" stroke="#7c3aed" stroke-width="3" stroke-dasharray="8 6"/>
  {polyline("same_image_token_safe_rate", "#2563eb")}
  {polyline("geometry_valid_reuse_upper_bound", "#16a34a")}
  {polyline("geometry_recoverable_moved_token_rate", "#f59e0b")}
  {labels}
  <text x="{gx + gw / 2}" y="{gy + gh + 52}" text-anchor="middle" class="small">camera x-shift (m)</text>
  <text x="{gx + 8}" y="{gy + 18}" class="small">100%</text>
  <text x="{gx + 8}" y="{gy + gh - 8}" class="small">0%</text>
  <text x="{gx + gw - 230}" y="{observed_line_y - 8:.1f}" class="small">observed primary VLA-Cache reuse: {100*observed:.2f}%</text>
  <rect x="120" y="420" width="14" height="14" fill="#2563eb"/><text x="142" y="432" class="small">same image-token safe budget</text>
  <rect x="120" y="446" width="14" height="14" fill="#16a34a"/><text x="142" y="458" class="small">geometry valid upper bound</text>
  <rect x="120" y="472" width="14" height="14" fill="#f59e0b"/><text x="142" y="484" class="small">geometry-recoverable moved-token budget</text>
  <line x1="480" y1="427" x2="530" y2="427" stroke="#7c3aed" stroke-width="3" stroke-dasharray="8 6"/><text x="542" y="432" class="small">observed official VLA-Cache primary reuse</text>
  <text x="480" y="468" class="note">At 0.05 m, observed reuse is above same-token safe budget, while geometry exposes moved-token reuse.</text>
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def main() -> int:
    cache_summary = load_observed_cache_reuse()
    geometry_rows = json.loads(GEOMETRY_ROWS.read_text(encoding="utf-8"))
    rows = build_gap_rows(cache_summary["primary_reuse_percent"], geometry_rows)
    write_json(cache_summary, rows)
    write_markdown(cache_summary, rows)
    write_svg(rows)
    print(REPORT_MD)
    print(REPORT_JSON)
    print(VISUAL_SVG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
