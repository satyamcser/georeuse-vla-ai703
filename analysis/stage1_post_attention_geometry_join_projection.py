#!/usr/bin/env python3
"""Project real post-attention VLA-Cache candidates onto camera-shift geometry."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from georeuse.experiments.vla_cache_geometry_join import join_post_attention_tokens_with_geometry
from georeuse.geometry import TokenCorrespondence


ROOT = Path(__file__).resolve().parents[1]
TRACE_JSONL = ROOT / (
    "artifacts/remote/stage1-vla-cache-attention-trace/"
    "with-cache-tasks-0-trials-1-seed-7-20260929Tstage1/"
    "vla_cache_selection_trace.jsonl"
)
REMOTE_TRACE_JSONL = Path(
    "/rhome/satyam/projects/georeuse-vla/runs/stage1-vla-cache-attention-trace/"
    "with-cache-tasks-0-trials-1-seed-7-20260929Tstage1/"
    "vla_cache_selection_trace.jsonl"
)
CORRESPONDENCE_ROOT = ROOT / (
    "artifacts/remote/libero-vla-cache-static-patch-probe/"
    "libero-spatial-task0-agentview-vla-cache-static-probe-20260929/artifacts"
)
REMOTE_CORRESPONDENCE_ROOT = Path(
    "/rhome/satyam/projects/georeuse-vla/runs/libero-vla-cache-static-patch-probe/"
    "libero-vla-cache-static-patch-probe/"
    "libero-spatial-task0-agentview-vla-cache-static-probe-20260929/artifacts"
)
REPORT_MD = ROOT / "analysis/stage1_post_attention_geometry_join_projection_20260929.md"
REPORT_JSON = ROOT / "analysis/stage1_post_attention_geometry_join_projection_20260929.json"
VISUAL_SVG = ROOT / (
    "artifacts/visual_proofs/stage1_post_attention_geometry_join_projection_20260929.svg"
)


def load_primary_trace_summaries() -> list[dict]:
    trace_path = TRACE_JSONL if TRACE_JSONL.exists() else REMOTE_TRACE_JSONL
    records = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [record["summary"] for record in records if record["summary"]["stream"] == "primary"]


def load_correspondence(path: Path) -> TokenCorrespondence:
    payload = json.loads(path.read_text(encoding="utf-8"))
    source_tokens = np.asarray(payload["source_token_indices"], dtype=np.int64)
    target_tokens = np.asarray(payload["target_token_indices"], dtype=np.int64)
    valid_mask = np.asarray(payload["valid_mask"], dtype=np.bool_)
    source_pixels = np.zeros((source_tokens.shape[0], 2), dtype=np.float64)
    target_pixels = np.full((source_tokens.shape[0], 2), np.nan, dtype=np.float64)
    world_points = np.full((source_tokens.shape[0], 3), np.nan, dtype=np.float64)
    valid_indices = np.asarray(payload["valid_source_token_indices"], dtype=np.int64)
    target_pixels[valid_indices] = np.asarray(payload["valid_target_pixels"], dtype=np.float64)
    world_points[valid_indices] = np.asarray(payload["valid_world_points_m"], dtype=np.float64)
    return TokenCorrespondence(
        source_token_indices=source_tokens,
        target_token_indices=target_tokens,
        source_pixels=source_pixels,
        target_pixels=target_pixels,
        world_points_m=world_points,
        valid_mask=valid_mask,
    )


def build_rows() -> list[dict]:
    trace_summaries = load_primary_trace_summaries()
    correspondence_root = (
        CORRESPONDENCE_ROOT if CORRESPONDENCE_ROOT.exists() else REMOTE_CORRESPONDENCE_ROOT
    )
    rows = []
    shifts = [0.0, 0.01, 0.03, 0.05]
    for sweep_index, shift in enumerate(shifts):
        correspondence = load_correspondence(
            correspondence_root / f"correspondence_shift_{sweep_index}.json"
        )
        joins = [
            join_post_attention_tokens_with_geometry(
                stream="primary",
                remaining_token_ids=summary["remaining_token_ids"],
                token_offset=int(summary["token_offset"]),
                correspondence=correspondence,
            )
            for summary in trace_summaries
        ]
        summaries = [asdict(join.summary) for join in joins]
        rows.append(
            {
                "camera_shift_x_m": shift,
                "trace_call_count": len(summaries),
                "mean_post_attention_candidate_count": _mean(
                    summaries, "post_attention_candidate_count"
                ),
                "mean_same_token_reuse_count": _mean(summaries, "same_token_reuse_count"),
                "mean_transported_token_count": _mean(summaries, "transported_token_count"),
                "mean_recompute_count": _mean(summaries, "recompute_count"),
                "mean_reuse_rate": _mean(summaries, "reuse_rate"),
                "mean_transport_rate": _mean(summaries, "transport_rate"),
                "mean_recompute_rate": _mean(summaries, "recompute_rate"),
            }
        )
    return rows


def write_outputs(rows: list[dict]) -> None:
    payload = {
        "method_note": (
            "Stress projection only: real primary-stream post-attention VLA-Cache token ids from "
            "one rollout are joined with separate agentview camera-shift geometry correspondences. "
            "This is not a same-frame direct rollout geometry measurement."
        ),
        "trace_jsonl": str(TRACE_JSONL),
        "correspondence_root": str(CORRESPONDENCE_ROOT),
        "rows": rows,
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(rows)
    write_svg(rows)


def write_markdown(rows: list[dict]) -> None:
    lines = [
        "# Stage 1 Projection: Post-Attention VLA-Cache Tokens vs Geometry",
        "",
        "This joins real primary-stream VLA-Cache token ids that survived `task_relevant_selection` with the existing calibrated `agentview` camera-shift geometry correspondences.",
        "",
        "Important limitation: this is a stress projection. The post-attention token ids come from a real rollout trace, while the geometry correspondences come from the separate camera-shift probe. The next step is same-frame RGB-D capture during the traced rollout.",
        "",
        "| camera_x_shift_m | traced calls | post-attention candidates | GeoReuse keep_% | transport_% | recompute_% | same-token kept | transported | recompute |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['camera_shift_x_m']:.2f} | "
            f"{row['trace_call_count']} | "
            f"{row['mean_post_attention_candidate_count']:.2f} | "
            f"{100*row['mean_reuse_rate']:.2f} | "
            f"{100*row['mean_transport_rate']:.2f} | "
            f"{100*row['mean_recompute_rate']:.2f} | "
            f"{row['mean_same_token_reuse_count']:.2f} | "
            f"{row['mean_transported_token_count']:.2f} | "
            f"{row['mean_recompute_count']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- At zero shift, all post-attention primary candidates are geometry-safe same-token reuse.",
            "- At `0.03-0.05 m`, the same post-attention candidate budget becomes heavily geometry-filtered in the camera-motion stress projection.",
            "- This completes the software bridge from official attention-filtered VLA-Cache ids to GeoReuse keep/transport/recompute decisions.",
            "- The direct result still requires capturing RGB-D/camera pose at the same cached-query frames in the rollout.",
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
  <text x="40" y="48" class="title">Post-Attention VLA-Cache Tokens vs Geometry</text>
  <text x="40" y="78" class="note">Stress projection: rollout post-attention primary token ids joined with camera-shift correspondence.</text>
  <rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1"/>
  <line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" class="axis"/>
  <line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" class="axis"/>
  {polyline("mean_reuse_rate", "#16a34a")}
  {polyline("mean_transport_rate", "#2563eb")}
  {polyline("mean_recompute_rate", "#dc2626")}
  {labels}
  <text x="{gx + gw / 2}" y="{gy + gh + 52}" text-anchor="middle" class="small">camera x-shift (m)</text>
  <rect x="120" y="440" width="14" height="14" fill="#16a34a"/><text x="142" y="452" class="small">GeoReuse keep/reuse</text>
  <rect x="120" y="466" width="14" height="14" fill="#2563eb"/><text x="142" y="478" class="small">GeoReuse transport</text>
  <rect x="120" y="492" width="14" height="14" fill="#dc2626"/><text x="142" y="504" class="small">GeoReuse recompute</text>
  <text x="440" y="452" class="note">Projection only; direct same-frame rollout geometry capture is next.</text>
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def _mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def main() -> int:
    rows = build_rows()
    write_outputs(rows)
    print(REPORT_MD)
    print(REPORT_JSON)
    print(VISUAL_SVG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
