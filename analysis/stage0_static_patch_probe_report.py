#!/usr/bin/env python3
"""Generate a report for the direct VLA-Cache static-patch probe."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / (
    "artifacts/remote/libero-vla-cache-static-patch-probe/"
    "libero-spatial-task0-agentview-vla-cache-static-probe-20260929"
)
ROWS_JSON = RUN_DIR / "artifacts/rows.json"
REPORT_MD = ROOT / "analysis/stage0_vla_cache_static_patch_probe_20260929.md"
REPORT_JSON = ROOT / "analysis/stage0_vla_cache_static_patch_probe_20260929.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage0_vla_cache_static_patch_probe_20260929.svg"


def load_rows() -> list[dict]:
    return json.loads(ROWS_JSON.read_text(encoding="utf-8"))


def compact_rows(rows: list[dict]) -> list[dict]:
    compact = []
    for row in rows:
        static_summary = row["static_summary"]
        corr = row["correspondence_summary"]
        compact.append(
            {
                "camera_shift_x_m": float(row["camera_shift_m"][0]),
                "official_static_patch_count": int(row["official_static_patch_count"]),
                "official_static_patch_rate": float(static_summary["selected_static_rate"]),
                "geometry_valid_rate": float(corr["valid_correspondence_rate"]),
                "same_token_valid_rate": float(corr["same_token_count"]) / float(corr["source_token_count"]),
                "selected_same_token_precision": float(static_summary["selected_same_token_precision"]),
                "selected_moved_or_invalid_rate": float(static_summary["selected_moved_or_invalid_rate"]),
                "selected_invalid_count": int(static_summary["selected_invalid_count"]),
                "selected_moved_token_count": int(static_summary["selected_moved_token_count"]),
                "same_token_recall": float(static_summary["same_token_recall"]),
                "moved_token_valid_count": int(static_summary["moved_token_valid_count"]),
                "mean_pixel_displacement_px": float(corr["mean_pixel_displacement_px"]),
                "georeuse_reuse_rate": (
                    float(row["georeuse_plan"]["reuse_rate"]) if "georeuse_plan" in row else None
                ),
                "georeuse_transport_rate": (
                    float(row["georeuse_plan"]["transport_rate"]) if "georeuse_plan" in row else None
                ),
            }
        )
    return compact


def write_json(rows: list[dict]) -> None:
    payload = {
        "method_note": (
            "Direct probe of official VLA-Cache find_static_patches on the same "
            "LIBERO camera-shifted frame pairs used for geometry correspondence. "
            "This covers the visual static-patch stage, before attention filtering."
        ),
        "run_dir": str(RUN_DIR),
        "rows": rows,
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(rows: list[dict]) -> None:
    lines = [
        "# Stage 0 Direct Probe: VLA-Cache Static Patches vs Geometry",
        "",
        "This report directly probes the official VLA-Cache visual static-patch selector, `find_static_patches`, on the same LIBERO camera-shifted frame pairs used by the geometry correspondence sweep.",
        "",
        "Scope: this measures the official visual static-patch stage before task-attention filtering. It is direct shifted-frame evidence, but it is not yet the full model-cache attention-filtered path.",
        "",
        f"Artifact root: `{RUN_DIR.relative_to(ROOT)}`",
        "",
        "| camera_x_shift_m | official_static_patch_% | geometry_valid_% | same_token_valid_% | selected_same_token_precision_% | selected_moved_or_invalid_% | selected_invalid_count | selected_moved_count |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['camera_shift_x_m']:.2f} | "
            f"{100*row['official_static_patch_rate']:.2f} | "
            f"{100*row['geometry_valid_rate']:.2f} | "
            f"{100*row['same_token_valid_rate']:.2f} | "
            f"{100*row['selected_same_token_precision']:.2f} | "
            f"{100*row['selected_moved_or_invalid_rate']:.2f} | "
            f"{row['selected_invalid_count']} | "
            f"{row['selected_moved_token_count']} |"
        )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- At `0.00 m` and `0.01 m`, selected static patches are geometry-safe in this scene: selected same-token precision is `100%`.",
            "- At `0.03 m`, the official static selector still marks `57.81%` of tokens static, but selected same-token precision drops to `39.19%`; `60.81%` of selected patches are moved or invalid under geometry.",
            "- At `0.05 m`, it still marks `53.12%` static, while selected same-token precision remains only `38.97%`; `61.03%` of selected patches are moved or invalid.",
            "- This directly supports the GeoReuse premise at the visual-static stage: image similarity alone can over-select reusable tokens under camera motion, while geometry identifies which tokens remain physically valid or need transport.",
            "",
            f"Machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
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

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 24px sans-serif; fill: #18212f; }}
    .small {{ font: 12px sans-serif; fill: #314158; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #9aa7b6; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">Direct VLA-Cache Static-Patch Probe vs Geometry</text>
  <text x="40" y="78" class="note">Official find_static_patches on LIBERO camera-shifted frame pairs, before attention filtering.</text>
  <rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1"/>
  <line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" class="axis"/>
  <line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" class="axis"/>
  {polyline("official_static_patch_rate", "#7c3aed")}
  {polyline("selected_same_token_precision", "#16a34a")}
  {polyline("selected_moved_or_invalid_rate", "#dc2626")}
  {labels}
  <text x="{gx + gw / 2}" y="{gy + gh + 52}" text-anchor="middle" class="small">camera x-shift (m)</text>
  <text x="{gx + 8}" y="{gy + 18}" class="small">100%</text>
  <text x="{gx + 8}" y="{gy + gh - 8}" class="small">0%</text>
  <rect x="120" y="420" width="14" height="14" fill="#7c3aed"/><text x="142" y="432" class="small">official static patch rate</text>
  <rect x="120" y="446" width="14" height="14" fill="#16a34a"/><text x="142" y="458" class="small">selected same-token precision</text>
  <rect x="120" y="472" width="14" height="14" fill="#dc2626"/><text x="142" y="484" class="small">selected moved or invalid rate</text>
  <text x="480" y="432" class="note">At 3-5 cm shift, static selection stays high but geometry-safe precision falls to about 39%.</text>
  <text x="480" y="458" class="note">This is direct shifted-frame evidence for geometry-aware cache transport/filtering.</text>
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def main() -> int:
    rows = compact_rows(load_rows())
    write_json(rows)
    write_markdown(rows)
    write_svg(rows)
    print(REPORT_MD)
    print(REPORT_JSON)
    print(VISUAL_SVG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
