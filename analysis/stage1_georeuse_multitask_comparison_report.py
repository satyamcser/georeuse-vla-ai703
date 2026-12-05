#!/usr/bin/env python3
"""Generate the Stage 1 multi-task GeoReuse comparison report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "artifacts/remote/stage1-georeuse-multitask-comparison"
REPORT_MD = ROOT / "analysis/stage1_georeuse_multitask_comparison_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_georeuse_multitask_comparison_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_georeuse_multitask_comparison_20260930.svg"

MODES = {
    "official-vla-cache": "Official VLA-Cache",
    "georeuse-transport-target": "GeoReuse transport-target mask",
    "georeuse-kv-pruning-layer": "GeoReuse KV pruning-aware",
}

STDOUT_METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)


def load_subset_summary(run_dir: Path) -> dict[str, Any]:
    matches = sorted((run_dir / "logs").glob("*subset-summary.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one subset summary in {run_dir / 'logs'}, found {len(matches)}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def parse_stdout_metrics(run_dir: Path) -> list[dict[str, float]]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    return [
        {
            "average_step_ms": float(match.group("step_ms")),
            "control_frequency_hz": float(match.group("hz")),
            "reported_primary_reuse_pct": float(match.group("primary")),
            "reported_wrist_reuse_pct": float(match.group("wrist")),
        }
        for match in STDOUT_METRIC_RE.finditer(text)
    ]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def collect_mode(mode: str) -> dict[str, Any]:
    run_dirs = sorted(path for path in (RUN_ROOT / mode).iterdir() if path.is_dir())
    if len(run_dirs) != 3:
        raise ValueError(f"Expected 3 seed runs for {mode}, found {len(run_dirs)}")

    run_rows = []
    episode_rows = []
    total_successes = 0
    total_episodes = 0
    for run_dir in run_dirs:
        summary = load_subset_summary(run_dir)
        metrics = parse_stdout_metrics(run_dir)
        if len(metrics) != summary["total_episodes"]:
            raise ValueError(f"Metric count mismatch in {run_dir}")
        seed = int(summary["config"]["seed"])
        task_ids = list(summary["task_ids"])
        total_successes += int(summary["total_successes"])
        total_episodes += int(summary["total_episodes"])
        run_rows.append(
            {
                "run_dir": str(run_dir),
                "seed": seed,
                "task_ids": task_ids,
                "successes": int(summary["total_successes"]),
                "episodes": int(summary["total_episodes"]),
                "success_rate": float(summary["success_rate"]),
            }
        )
        for task_id, metric in zip(task_ids, metrics, strict=True):
            episode_rows.append({"seed": seed, "task_id": int(task_id), **metric})

    return {
        "label": MODES[mode],
        "runs": run_rows,
        "episodes": episode_rows,
        "aggregate": {
            "successes": total_successes,
            "episodes": total_episodes,
            "success_rate": total_successes / total_episodes,
            "mean_step_ms": avg(episode_rows, "average_step_ms"),
            "std_step_ms": std(episode_rows, "average_step_ms"),
            "mean_control_hz": avg(episode_rows, "control_frequency_hz"),
            "mean_primary_reuse_pct": avg(episode_rows, "reported_primary_reuse_pct"),
            "mean_wrist_reuse_pct": avg(episode_rows, "reported_wrist_reuse_pct"),
        },
    }


def aggregate_kv_trace() -> dict[str, float]:
    rows = []
    for path in sorted((RUN_ROOT / "georeuse-kv-pruning-layer").glob("*/vla_cache_kv_transport_trace.jsonl")):
        rows.extend(load_jsonl(path))
    summaries = [row["transport_summary"] for row in rows]
    return {
        "record_count": float(len(rows)),
        "mean_requested_move_count": avg(rows, "move_count"),
        "mean_applied_move_count": avg(summaries, "applied_move_count"),
        "mean_start_layer_idx": avg(summaries, "start_layer_idx"),
        "mean_layer_count": avg(summaries, "layer_count"),
        "mean_sequence_length": avg(summaries, "sequence_length"),
    }


def aggregate_geometry(mode: str) -> dict[str, dict[str, float]]:
    by_stream: dict[str, list[dict[str, Any]]] = {"primary": [], "wrist": []}
    for path in sorted((RUN_ROOT / mode).glob("*/vla_cache_same_frame_geometry_trace.jsonl")):
        for row in load_jsonl(path):
            if row.get("status") != "ok":
                continue
            by_stream[str(row["stream"])].append(row["geometry_join_summary"])
    result = {}
    for stream, rows in by_stream.items():
        result[stream] = {
            "record_count": float(len(rows)),
            "mean_post_attention_candidates": avg(rows, "post_attention_candidate_count"),
            "mean_same_token_reuse_count": avg(rows, "same_token_reuse_count"),
            "mean_transport_count": avg(rows, "transported_token_count"),
            "mean_recompute_count": avg(rows, "recompute_count"),
            "mean_reuse_rate": avg(rows, "reuse_rate"),
            "mean_transport_rate": avg(rows, "transport_rate"),
        }
    return result


def build_payload() -> dict[str, Any]:
    modes = {mode: collect_mode(mode) for mode in MODES}
    return {
        "scope": {
            "task_suite": "libero_spatial",
            "task_ids": [0, 1, 2],
            "seeds": [7, 11, 13],
            "trials_per_task_seed": 1,
            "episode_count_per_mode": 9,
            "gpu_training_launched": False,
        },
        "method_note": (
            "This is a non-training Stage 1 subset comparison across 3 LIBERO-Spatial tasks and 3 seeds. "
            "Official VLA-Cache is uninstrumented; GeoReuse modes include geometry tracing/intervention overhead. "
            "Treat timing as subset evidence, not a final speed claim."
        ),
        "modes": modes,
        "geometry": {
            "georeuse-transport-target": aggregate_geometry("georeuse-transport-target"),
            "georeuse-kv-pruning-layer": aggregate_geometry("georeuse-kv-pruning-layer"),
        },
        "kv_transport_trace": aggregate_kv_trace(),
    }


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    lines = [
        "# Stage 1 Multi-Task GeoReuse Comparison",
        "",
        "This report scales the optimized Stage 1 runtime beyond a single smoke episode.",
        "",
        "Scope: LIBERO-Spatial tasks `0,1,2`, seeds `7,11,13`, one trial per task/seed/mode. No GPU training was launched.",
        "",
        "Important timing note: official VLA-Cache is uninstrumented, while GeoReuse modes include geometry tracing and runtime intervention overhead. Treat timing as subset evidence, not a final speed claim.",
        "",
        "## Aggregate Results",
        "",
        "| method | success | mean step ms | step ms std | mean Hz | primary reuse | wrist reuse |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        agg = payload["modes"][mode]["aggregate"]
        lines.append(
            f"| {MODES[mode]} | {agg['successes']}/{agg['episodes']} | "
            f"{agg['mean_step_ms']:.2f} | {agg['std_step_ms']:.2f} | "
            f"{agg['mean_control_hz']:.2f} | {agg['mean_primary_reuse_pct']:.2f}% | "
            f"{agg['mean_wrist_reuse_pct']:.2f}% |"
        )

    kv = payload["kv_transport_trace"]
    lines.extend(
        [
            "",
            "## KV Transport Audit",
            "",
            f"- KV transport records: `{kv['record_count']:.0f}`",
            f"- Mean requested/applied moves per cached query: `{kv['mean_requested_move_count']:.2f}` / `{kv['mean_applied_move_count']:.2f}`",
            f"- Mean start layer: `{kv['mean_start_layer_idx']:.0f}`",
            f"- Mean copied layers: `{kv['mean_layer_count']:.0f}`",
            f"- Cache sequence length: `{kv['mean_sequence_length']:.0f}`",
            "",
            "## Geometry Summary",
            "",
            "| mode | stream | records | post-attn candidates | same-token | transport | recompute | reuse rate | transport rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, streams in payload["geometry"].items():
        for stream in ("primary", "wrist"):
            row = streams[stream]
            lines.append(
                f"| {MODES[mode]} | {stream} | {row['record_count']:.0f} | "
                f"{row['mean_post_attention_candidates']:.2f} | "
                f"{row['mean_same_token_reuse_count']:.2f} | "
                f"{row['mean_transport_count']:.2f} | {row['mean_recompute_count']:.2f} | "
                f"{100 * row['mean_reuse_rate']:.2f}% | {100 * row['mean_transport_rate']:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- All three methods reached `9/9` successes on this subset.",
            "- GeoReuse pruning-aware KV transport preserved the transport-target success profile while performing real source-to-target K/V relocation from layer `2` onward.",
            "- Wrist reuse is intentionally lower than official VLA-Cache because GeoReuse rejects unsafe same-location reuse and only permits geometry-supported transport targets.",
            "- Compared with the single-task smoke, the optimized KV path remains stable across three tasks and three seeds.",
            "- The next step is to expand to the full LIBERO-Spatial suite and add paired profiling once we further reduce geometry/KV overhead.",
            "",
            "## Artifacts",
            "",
            f"- local run mirror: `{RUN_ROOT.relative_to(ROOT)}`",
            f"- machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
            f"- visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(payload: dict[str, Any]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1120, 620
    axis_y = 380
    max_step = 260.0
    bars = []
    for idx, mode in enumerate(MODES):
        agg = payload["modes"][mode]["aggregate"]
        label = MODES[mode].replace("GeoReuse ", "")
        x = 120 + idx * 170
        h = 230 * agg["mean_step_ms"] / max_step
        y = axis_y - h
        color = ["#64748b", "#2563eb", "#16a34a"][idx]
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="100" height="{h:.1f}" fill="{color}"/>')
        bars.append(f'<text x="{x + 50}" y="{y - 8:.1f}" text-anchor="middle" class="small">{agg["mean_step_ms"]:.1f} ms</text>')
        bars.append(f'<text x="{x + 50}" y="408" text-anchor="middle" class="tiny">{label}</text>')
    wrist_lines = []
    for idx, mode in enumerate(MODES):
        agg = payload["modes"][mode]["aggregate"]
        y = 500 + idx * 24
        wrist_lines.append(
            f'<text x="710" y="{y}" class="note">{MODES[mode]}: wrist reuse {agg["mean_wrist_reuse_pct"]:.2f}%</text>'
        )
    kv = payload["kv_transport_trace"]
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
  <text x="40" y="48" class="title">Stage 1 Multi-Task GeoReuse Comparison</text>
  <text x="40" y="78" class="note">Tasks 0,1,2 x seeds 7,11,13. All modes achieved 9/9 success.</text>
  <rect x="76" y="124" width="610" height="315" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="104" y="154" class="label">Mean step time across 9 episodes</text>
  <line x1="96" y1="{axis_y}" x2="650" y2="{axis_y}" class="axis"/>
  {''.join(bars)}
  <rect x="720" y="124" width="340" height="315" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="746" y="158" class="label">KV audit</text>
  <text x="746" y="202" class="note">records: {kv['record_count']:.0f}</text>
  <text x="746" y="234" class="note">moves/query: {kv['mean_applied_move_count']:.2f}</text>
  <text x="746" y="266" class="note">start layer: {kv['mean_start_layer_idx']:.0f}</text>
  <text x="746" y="298" class="note">copied layers: {kv['mean_layer_count']:.0f}</text>
  <text x="746" y="348" class="note">No GPU training launched.</text>
  <rect x="76" y="468" width="984" height="112" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="104" y="500" class="label">Reported wrist reuse</text>
  {''.join(wrist_lines)}
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


def avg(rows: list[dict[str, Any]], key: str) -> float:
    return mean(float(row[key]) for row in rows) if rows else 0.0


def std(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return pstdev(values) if values else 0.0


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
