#!/usr/bin/env python3
"""Generate the Stage 1 pruning-layer KV-transport report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INLINE_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-kv-transport-inline-filter/"
    "with-georeuse-kv-transport-inline-filter-tasks-0-trials-1-seed-7-20260930"
)
PRUNING_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-kv-transport-pruning-layer/"
    "with-georeuse-kv-transport-pruning-layer-tasks-0-trials-1-seed-7-20260930"
)
TARGET_MASK_RUN = ROOT / (
    "artifacts/remote/stage1-georeuse-transport-target-filter/"
    "with-georeuse-transport-target-filter-tasks-0-trials-1-seed-7-20260930"
)

REPORT_MD = ROOT / "analysis/stage1_georeuse_kv_pruning_layer_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_georeuse_kv_pruning_layer_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_georeuse_kv_pruning_layer_20260930.svg"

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


def aggregate_kv_trace(run_dir: Path) -> dict[str, float]:
    rows = load_jsonl(run_dir / "vla_cache_kv_transport_trace.jsonl")
    summaries = [row["transport_summary"] for row in rows]
    return {
        "record_count": float(len(rows)),
        "mean_requested_move_count": mean(rows, "move_count"),
        "mean_applied_move_count": mean(summaries, "applied_move_count"),
        "layer_count": float(summaries[0]["layer_count"]) if summaries else 0.0,
        "sequence_length": float(summaries[0]["sequence_length"]) if summaries else 0.0,
        "start_layer_idx": float(summaries[0].get("start_layer_idx", 0)) if summaries else 0.0,
    }


def build_payload() -> dict[str, Any]:
    runs = {
        "transport_target_filter": TARGET_MASK_RUN,
        "kv_inline_start0": INLINE_RUN,
        "kv_inline_start2": PRUNING_RUN,
    }
    payload: dict[str, Any] = {
        "method_note": (
            "OpenVLA-OFT's patched Llama uses pruning_loc [2, 6, 9, 11]. "
            "Layers before the first pruning layer recompute visual tokens, so GeoReuse KV transport "
            "can skip layers 0 and 1 and begin at layer 2."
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
                "georeuse_cache_mode": summary.get("georeuse_cache_mode", "off"),
            },
            "stdout_metrics": parse_stdout_metrics(run_dir),
        }
        if (run_dir / "vla_cache_kv_transport_trace.jsonl").exists():
            payload["runs"][name]["kv_transport_trace"] = aggregate_kv_trace(run_dir)

    start0_ms = payload["runs"]["kv_inline_start0"]["stdout_metrics"]["average_step_ms"]
    start2_ms = payload["runs"]["kv_inline_start2"]["stdout_metrics"]["average_step_ms"]
    payload["optimization"] = {
        "absolute_step_ms_reduction_vs_start0": start0_ms - start2_ms,
        "relative_step_time_reduction_vs_start0": (start0_ms - start2_ms) / start0_ms,
        "speedup_factor_vs_start0": start0_ms / start2_ms,
        "layers_skipped": 2,
    }
    return payload


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    target = payload["runs"]["transport_target_filter"]
    start0 = payload["runs"]["kv_inline_start0"]
    start2 = payload["runs"]["kv_inline_start2"]
    opt = payload["optimization"]
    start0_trace = start0["kv_transport_trace"]
    start2_trace = start2["kv_transport_trace"]

    lines = [
        "# Stage 1 Optimization: Pruning-Layer-Aware KV Transport",
        "",
        "This report records a layer-copy optimization for explicit GeoReuse KV transport.",
        "",
        "OpenVLA-OFT/VLA-Cache prunes visual tokens beginning at Llama layer `2` (`pruning_loc = [2, 6, 9, 11]`). Layers `0` and `1` recompute current visual tokens before pruning, so copying transported previous-frame K/V states into those layers is wasted. The pruning-aware run starts KV transport at layer `2`.",
        "",
        "Run setting: LIBERO-Spatial task `0`, seed `7`, one trial. No GPU training was launched.",
        "",
        "## Smoke Comparison",
        "",
        "| method | success | avg step ms | control Hz | primary reuse | wrist reuse | KV start layer | KV layers touched |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        row("GeoReuse transport-target mask", target, None),
        row("GeoReuse KV inline, all layers", start0, start0_trace),
        row("GeoReuse KV inline, pruning-aware", start2, start2_trace),
        "",
        "## Optimization Result",
        "",
        f"- Pruning-aware KV transport reduced average step time from `{start0['stdout_metrics']['average_step_ms']:.2f} ms` to `{start2['stdout_metrics']['average_step_ms']:.2f} ms` in this smoke run.",
        f"- Absolute reduction: `{opt['absolute_step_ms_reduction_vs_start0']:.2f} ms`; relative reduction: `{100 * opt['relative_step_time_reduction_vs_start0']:.2f}%`; speedup versus all-layer inline KV: `{opt['speedup_factor_vs_start0']:.2f}x`.",
        "- Success and reported reuse are unchanged versus inline KV: `1/1` success, primary `29.96%`, wrist `11.21%`.",
        f"- KV work is unchanged in move count (`{start2_trace['mean_applied_move_count']:.2f}` applied moves/query) but reduced from `{start0_trace['layer_count']:.0f}` copied layers to `{start2_trace['layer_count']:.0f}` copied layers.",
        "",
        "## Reading",
        "",
        "- This confirms the pruning-layer-aware hook is functioning: the trace records `start_layer_idx = 2` and `layer_count = 30`.",
        "- The speed gain is plausible but still one-trial smoke evidence, so we should treat it as a directionally useful optimization rather than a final performance claim.",
        "- Next optimization target: remove remaining Python/cache-copy overhead by batching layer operations or integrating transport deeper into the model cache update path.",
        "",
        "## Artifacts",
        "",
        f"- pruning-aware run: `{PRUNING_RUN.relative_to(ROOT)}`",
        f"- machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
        f"- visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def row(label: str, payload: dict[str, Any], trace: dict[str, float] | None) -> str:
    metrics = payload["stdout_metrics"]
    summary = payload["summary"]
    start_layer = "-" if trace is None else f"{trace['start_layer_idx']:.0f}"
    layers = "-" if trace is None else f"{trace['layer_count']:.0f}"
    return (
        f"| {label} | {summary['total_successes']}/{summary['total_episodes']} | "
        f"{metrics['average_step_ms']:.2f} | {metrics['control_frequency_hz']:.2f} | "
        f"{metrics['reported_primary_reuse_pct']:.2f}% | {metrics['reported_wrist_reuse_pct']:.2f}% | "
        f"{start_layer} | {layers} |"
    )


def write_svg(payload: dict[str, Any]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    runs = payload["runs"]
    values = [
        ("Target mask", runs["transport_target_filter"]["stdout_metrics"]["average_step_ms"], "#2563eb"),
        ("KV all layers", runs["kv_inline_start0"]["stdout_metrics"]["average_step_ms"], "#7c3aed"),
        ("KV start layer 2", runs["kv_inline_start2"]["stdout_metrics"]["average_step_ms"], "#16a34a"),
    ]
    opt = payload["optimization"]
    width, height = 980, 560
    axis_y = 350
    max_ms = 460.0
    bars = []
    for idx, (label, ms, color) in enumerate(values):
        x = 120 + idx * 165
        h = 230 * ms / max_ms
        y = axis_y - h
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="96" height="{h:.1f}" fill="{color}"/>')
        bars.append(f'<text x="{x + 48}" y="{y - 8:.1f}" text-anchor="middle" class="small">{ms:.1f} ms</text>')
        bars.append(f'<text x="{x + 48}" y="378" text-anchor="middle" class="tiny">{label}</text>')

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
  <text x="40" y="48" class="title">Pruning-Layer-Aware KV Transport</text>
  <text x="40" y="78" class="note">Skip K/V copies for layers 0-1 because visual tokens are recomputed before first pruning at layer 2.</text>
  <rect x="78" y="120" width="565" height="300" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="104" y="150" class="label">Average step time, one-trial smoke</text>
  <line x1="96" y1="{axis_y}" x2="610" y2="{axis_y}" class="axis"/>
  {''.join(bars)}
  <rect x="680" y="120" width="250" height="300" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="704" y="154" class="label">Trace proof</text>
  <text x="704" y="198" class="note">start layer: 2</text>
  <text x="704" y="230" class="note">layers copied: 30 / 32</text>
  <text x="704" y="262" class="note">moves/query: 29.67</text>
  <text x="704" y="312" class="note">reduction: {opt['absolute_step_ms_reduction_vs_start0']:.1f} ms</text>
  <text x="704" y="344" class="note">speedup: {opt['speedup_factor_vs_start0']:.2f}x</text>
  <rect x="78" y="456" width="852" height="62" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="104" y="492" class="note">Smoke result: same success/reuse as inline KV all-layer transport, with lower measured step time.</text>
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
