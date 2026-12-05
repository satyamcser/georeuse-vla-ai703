#!/usr/bin/env python3
"""Generate the Stage 1 GeoReuse transport-target comparison report."""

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
SAME_TOKEN_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-runtime-mask/"
    "with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930"
)
TRANSPORT_TARGET_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-transport-target-filter/"
    "with-georeuse-transport-target-filter-tasks-0-trials-1-seed-7-20260930"
)

REPORT_MD = ROOT / "analysis/stage1_georeuse_transport_target_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_georeuse_transport_target_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_georeuse_transport_target_20260930.svg"

STDOUT_METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)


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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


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
            "mean_transport_rate": mean(joins, "transport_rate"),
            "mean_recompute_rate": mean(joins, "recompute_rate"),
            "mean_moved_token_rate": mean(corr, "moved_token_rate"),
        }
    return result


def aggregate_transport_target_acceptance(run_dir: Path) -> dict[str, dict[str, float]]:
    rows = load_jsonl(run_dir / "vla_cache_same_frame_geometry_trace.jsonl")
    by_stream: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        stream = row["stream"]
        query_index = int(row["query_index"])
        payload = json.loads(
            (
                run_dir / f"geometry_correspondence_query_{query_index:04d}_{stream}.json"
            ).read_text(encoding="utf-8")
        )
        summary = row["selection_summary"]
        target_tokens = [int(value) for value in payload["target_token_indices"]]
        valid_mask = [bool(value) for value in payload["valid_mask"]]
        remaining_raw = [
            rotate_patch_id_180(int(patch_id)) for patch_id in summary["remaining_patch_ids"]
        ]
        top_attention_vla = {int(patch_id) for patch_id in summary.get("top_attention_patch_ids", [])}
        reusable_targets = []
        reusable_decisions = []
        for raw_source in remaining_raw:
            if raw_source < 0 or raw_source >= len(target_tokens):
                continue
            target_raw = int(target_tokens[raw_source])
            if not valid_mask[raw_source] or target_raw < 0:
                continue
            reusable_targets.append(target_raw)
            reusable_decisions.append((raw_source, target_raw))
        collision_targets = {
            target for target in reusable_targets if reusable_targets.count(target) > 1
        }
        same_allowed = 0
        transport_allowed = 0
        attention_blocked = 0
        allowed_target_tokens: set[int] = set()
        for raw_source, target_raw in reusable_decisions:
            if target_raw in collision_targets:
                continue
            target_vla = rotate_patch_id_180(target_raw)
            if target_vla in top_attention_vla:
                attention_blocked += 1
                continue
            allowed_target_tokens.add(target_vla + int(summary["token_offset"]))
            if target_raw == raw_source:
                same_allowed += 1
            else:
                transport_allowed += 1
        by_stream[stream].append(
            {
                "allowed_target_count": float(len(allowed_target_tokens)),
                "same_allowed_count": float(same_allowed),
                "transport_allowed_count": float(transport_allowed),
                "attention_blocked_count": float(attention_blocked),
            }
        )

    return {
        stream: {
            "mean_allowed_target_count": mean(rows, "allowed_target_count"),
            "mean_same_allowed_count": mean(rows, "same_allowed_count"),
            "mean_transport_allowed_count": mean(rows, "transport_allowed_count"),
            "mean_attention_blocked_count": mean(rows, "attention_blocked_count"),
        }
        for stream, rows in sorted(by_stream.items())
    }


def build_payload() -> dict[str, Any]:
    runs = {
        "official_vla_cache": OFFICIAL_RUN,
        "georeuse_same_token_filter": SAME_TOKEN_RUN,
        "georeuse_transport_target_filter": TRANSPORT_TARGET_RUN,
    }
    payload: dict[str, Any] = {
        "method_note": (
            "Transport-target filter is an intermediate runtime bridge. It maps valid geometry "
            "TRANSPORT decisions to current target token ids in the upstream VLA-Cache pruning "
            "interface while preserving top-attention target patches for recomputation. It is "
            "not yet full KV/state transport."
        ),
        "runs": {},
    }
    for name, run_dir in runs.items():
        summary = load_subset_summary(run_dir)
        payload["runs"][name] = {
            "run_dir": str(run_dir),
            "summary": {
                "success_rate": summary["success_rate"],
                "total_successes": summary["total_successes"],
                "total_episodes": summary["total_episodes"],
                "task_ids": summary["task_ids"],
                "seed": summary["config"]["seed"],
                "georeuse_cache_mode": summary.get("georeuse_cache_mode", "off"),
            },
            "stdout_metrics": parse_stdout_metrics(run_dir),
            "geometry_trace": aggregate_geometry_trace(run_dir),
        }
    payload["runs"]["georeuse_transport_target_filter"][
        "transport_target_acceptance"
    ] = aggregate_transport_target_acceptance(TRANSPORT_TARGET_RUN)
    return payload


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    runs = payload["runs"]
    lines = [
        "# Stage 1 Runtime: GeoReuse Transport-Target Filter",
        "",
        "This report compares three one-trial LIBERO-Spatial task-0 smoke runs: official VLA-Cache, GeoReuse same-token filtering, and the new GeoReuse transport-target filtering mode.",
        "",
        "Transport-target filtering is an intermediate bridge, not final transported KV/state reuse. It remaps geometry-approved moved candidates to their current target token ids inside the upstream VLA-Cache pruning interface, while leaving top-attention target patches for recomputation.",
        "",
        "Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.",
        "",
        "## Smoke Comparison",
        "",
        "| method | success | avg step ms | control Hz | primary reuse reported | wrist reuse reported |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "official_vla_cache": "official VLA-Cache",
        "georeuse_same_token_filter": "GeoReuse same-token filter",
        "georeuse_transport_target_filter": "GeoReuse transport-target filter",
    }
    for key in labels:
        row = runs[key]
        summary = row["summary"]
        metrics = row["stdout_metrics"]
        lines.append(
            f"| {labels[key]} | {summary['total_successes']}/{summary['total_episodes']} | "
            f"{metrics['average_step_ms']:.2f} | {metrics['control_frequency_hz']:.2f} | "
            f"{metrics['reported_primary_reuse_pct']:.2f}% | {metrics['reported_wrist_reuse_pct']:.2f}% |"
        )

    target = runs["georeuse_transport_target_filter"]
    trace = target["geometry_trace"]
    acceptance = target["transport_target_acceptance"]
    lines.extend(
        [
            "",
            "Timing is smoke-level only. These runs verify behavior and produce implementation evidence; final speed claims need paired multi-task, multi-seed profiling.",
            "",
            "## Transport-Target Geometry Accounting",
            "",
            "| stream | calls | post-attention candidates | same-token candidates | transport candidates | recompute candidates | allowed target ids | allowed transported ids | attention-blocked targets | moved token_% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stream in ["primary", "wrist"]:
        g = trace[stream]
        a = acceptance[stream]
        lines.append(
            f"| {stream} | {g['call_count']:.0f} | "
            f"{g['mean_post_attention_candidate_count']:.2f} | "
            f"{g['mean_same_token_reuse_count']:.2f} | "
            f"{g['mean_transported_token_count']:.2f} | "
            f"{g['mean_recompute_count']:.2f} | "
            f"{a['mean_allowed_target_count']:.2f} | "
            f"{a['mean_transport_allowed_count']:.2f} | "
            f"{a['mean_attention_blocked_count']:.2f} | "
            f"{100 * g['mean_moved_token_rate']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- Transport-target mode preserves task success in this smoke run: `1/1`.",
            "- Wrist reported reuse rises from `0.75%` with same-token filtering to `10.65%` with transport-target filtering.",
            "- The wrist stream still exposes more geometry opportunity than the upstream pruning bridge realizes: `37.90` transport candidates/query are traced, `28.20` are allowed after the attention guard, and the final reported wrist reuse is `10.65%`.",
            "- This supports the next deeper implementation: true transported KV/cache-state injection, with explicit source-to-target state movement rather than only target-position pruning.",
            "- Do not present the `264.33 ms` timing as a final speedup claim; it is a one-trial smoke measurement.",
            "",
            "## Artifacts",
            "",
            f"- official run: `{OFFICIAL_RUN.relative_to(ROOT)}`",
            f"- same-token GeoReuse run: `{SAME_TOKEN_RUN.relative_to(ROOT)}`",
            f"- transport-target GeoReuse run: `{TRANSPORT_TARGET_RUN.relative_to(ROOT)}`",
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
        (
            "Official",
            runs["official_vla_cache"]["stdout_metrics"]["reported_wrist_reuse_pct"],
            "#64748b",
        ),
        (
            "Same-token",
            runs["georeuse_same_token_filter"]["stdout_metrics"]["reported_wrist_reuse_pct"],
            "#16a34a",
        ),
        (
            "Transport-target",
            runs["georeuse_transport_target_filter"]["stdout_metrics"][
                "reported_wrist_reuse_pct"
            ],
            "#2563eb",
        ),
    ]
    trace = runs["georeuse_transport_target_filter"]["geometry_trace"]["wrist"]
    acceptance = runs["georeuse_transport_target_filter"]["transport_target_acceptance"]["wrist"]
    width, height = 1080, 620
    axis_y = 330
    bars = []
    for idx, (label, pct, color) in enumerate(values):
        x = 115 + idx * 175
        h = 220 * pct / 40.0
        y = axis_y - h
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="96" height="{h:.1f}" fill="{color}"/>')
        bars.append(f'<text x="{x + 48}" y="{y - 8:.1f}" text-anchor="middle" class="small">{pct:.2f}%</text>')
        bars.append(f'<text x="{x + 48}" y="356" text-anchor="middle" class="tiny">{label}</text>')

    total = trace["mean_post_attention_candidate_count"]
    parts = [
        ("same", acceptance["mean_same_allowed_count"], "#16a34a"),
        ("transport allowed", acceptance["mean_transport_allowed_count"], "#2563eb"),
        ("attention blocked", acceptance["mean_attention_blocked_count"], "#f59e0b"),
        ("recompute", trace["mean_recompute_count"], "#dc2626"),
    ]
    current_x = 675
    split_w = 300
    split_rects = []
    for label, value, color in parts:
        w = split_w * value / total
        split_rects.append(f'<rect x="{current_x:.1f}" y="214" width="{w:.1f}" height="48" fill="{color}"/>')
        split_rects.append(f'<text x="{current_x + w / 2:.1f}" y="282" text-anchor="middle" class="tiny">{label}</text>')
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
  <text x="40" y="48" class="title">GeoReuse Transport-Target Runtime Bridge</text>
  <text x="40" y="78" class="note">One-trial LIBERO-Spatial smoke comparison. Transport-target raises wrist reuse while preserving success, but true KV transport is still next.</text>
  <rect x="78" y="118" width="548" height="270" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="100" y="148" class="label">Reported wrist reuse</text>
  <line x1="95" y1="{axis_y}" x2="585" y2="{axis_y}" class="axis"/>
  {''.join(bars)}
  <rect x="650" y="118" width="378" height="270" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="674" y="148" class="label">Transport-target wrist accounting</text>
  {''.join(split_rects)}
  <text x="674" y="325" class="note">Post-attention candidates/query: {total:.1f}</text>
  <text x="674" y="352" class="note">Allowed transported targets/query: {acceptance['mean_transport_allowed_count']:.1f}</text>
  <rect x="78" y="426" width="950" height="112" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="102" y="462" class="label">Smoke result</text>
  <text x="102" y="494" class="note">Success: official 1/1, same-token 1/1, transport-target 1/1. Timing remains smoke-level only.</text>
  <text x="102" y="522" class="note">Next: true source-to-target KV/cache-state transport instead of only target-position pruning.</text>
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def rotate_patch_id_180(patch_id: int, rows: int = 16, cols: int = 16) -> int:
    row, col = divmod(patch_id, cols)
    return (rows - 1 - row) * cols + (cols - 1 - col)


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
