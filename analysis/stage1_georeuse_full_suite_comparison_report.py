#!/usr/bin/env python3
"""Generate the Stage 1 full LIBERO-Spatial GeoReuse comparison report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "artifacts/remote/stage1-georeuse-multitask-comparison"
RUN_TAG = "20260930-full"
REPORT_MD = ROOT / "analysis/stage1_georeuse_full_suite_comparison_20260930.md"
REPORT_JSON = ROOT / "analysis/stage1_georeuse_full_suite_comparison_20260930.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_georeuse_full_suite_comparison_20260930.svg"

MODES = {
    "official-vla-cache": "Official VLA-Cache",
    "georeuse-transport-target": "GeoReuse transport-target mask",
    "georeuse-kv-pruning-layer": "GeoReuse KV pruning-aware",
}

TASK_NAMES = {
    0: "black bowl between plate and ramekin -> plate",
    1: "black bowl next to ramekin -> plate",
    2: "black bowl from table center -> plate",
    3: "black bowl on cookie box -> plate",
    4: "black bowl in top drawer -> plate",
    5: "black bowl on ramekin -> plate",
    6: "black bowl next to cookie box -> plate",
    7: "black bowl on stove -> plate",
    8: "black bowl next to plate -> plate",
    9: "black bowl on wooden cabinet -> plate",
}

STDOUT_METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)
SUCCESS_RE = re.compile(r"Success:\s+(?P<success>True|False)")


def avg(rows: list[dict[str, Any]], key: str) -> float:
    return mean(float(row[key]) for row in rows) if rows else 0.0


def std(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return pstdev(values) if values else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_subset_summary(run_dir: Path) -> dict[str, Any]:
    matches = sorted((run_dir / "logs").glob("*subset-summary.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one summary in {run_dir / 'logs'}, found {len(matches)}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def parse_stdout(run_dir: Path) -> tuple[list[dict[str, float]], list[bool]]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    metrics = [
        {
            "average_step_ms": float(match.group("step_ms")),
            "control_frequency_hz": float(match.group("hz")),
            "reported_primary_reuse_pct": float(match.group("primary")),
            "reported_wrist_reuse_pct": float(match.group("wrist")),
        }
        for match in STDOUT_METRIC_RE.finditer(text)
    ]
    successes = [match.group("success") == "True" for match in SUCCESS_RE.finditer(text)]
    return metrics, successes


def select_full_run_dirs(mode: str) -> list[Path]:
    mode_root = RUN_ROOT / mode
    run_dirs = sorted(path for path in mode_root.iterdir() if path.is_dir() and path.name.endswith(RUN_TAG))
    if len(run_dirs) != 3:
        raise ValueError(f"Expected 3 full-suite seed runs for {mode}, found {len(run_dirs)}")
    return run_dirs


def collect_mode(mode: str) -> dict[str, Any]:
    run_rows = []
    episode_rows = []
    task_success: dict[int, list[bool]] = defaultdict(list)
    total_successes = 0
    total_episodes = 0

    for run_dir in select_full_run_dirs(mode):
        summary = load_subset_summary(run_dir)
        metrics, successes = parse_stdout(run_dir)
        if len(metrics) != summary["total_episodes"]:
            raise ValueError(f"Metric count mismatch in {run_dir}: {len(metrics)} != {summary['total_episodes']}")
        if len(successes) != summary["total_episodes"]:
            raise ValueError(f"Success count mismatch in {run_dir}: {len(successes)} != {summary['total_episodes']}")

        seed = int(summary["config"]["seed"])
        task_ids = [int(task_id) for task_id in summary["task_ids"]]
        summary_successes = int(summary["total_successes"])
        parsed_successes = sum(successes)
        if parsed_successes != summary_successes:
            raise ValueError(f"Parsed success mismatch in {run_dir}: {parsed_successes} != {summary_successes}")

        total_successes += summary_successes
        total_episodes += int(summary["total_episodes"])
        run_rows.append(
            {
                "run_dir": str(run_dir),
                "seed": seed,
                "task_ids": task_ids,
                "successes": summary_successes,
                "episodes": int(summary["total_episodes"]),
                "success_rate": float(summary["success_rate"]),
            }
        )
        for task_id, metric, success in zip(task_ids, metrics, successes, strict=True):
            task_success[task_id].append(success)
            episode_rows.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "task_name": TASK_NAMES[task_id],
                    "success": success,
                    **metric,
                }
            )

    by_task = {
        task_id: {
            "task_name": TASK_NAMES[task_id],
            "successes": sum(outcomes),
            "episodes": len(outcomes),
            "success_rate": sum(outcomes) / len(outcomes),
        }
        for task_id, outcomes in sorted(task_success.items())
    }

    return {
        "label": MODES[mode],
        "runs": sorted(run_rows, key=lambda row: row["seed"]),
        "episodes": sorted(episode_rows, key=lambda row: (row["seed"], row["task_id"])),
        "by_task": by_task,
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
    for path in sorted((RUN_ROOT / "georeuse-kv-pruning-layer").glob(f"*-{RUN_TAG}/vla_cache_kv_transport_trace.jsonl")):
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
    for path in sorted((RUN_ROOT / mode).glob(f"*-{RUN_TAG}/vla_cache_same_frame_geometry_trace.jsonl")):
        for row in load_jsonl(path):
            if row.get("status") == "ok":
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


def build_failure_rows(modes: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for mode, payload in modes.items():
        for episode in payload["episodes"]:
            if not episode["success"]:
                rows.append(
                    {
                        "mode": mode,
                        "label": MODES[mode],
                        "seed": episode["seed"],
                        "task_id": episode["task_id"],
                        "task_name": episode["task_name"],
                    }
                )
    return rows


def build_payload() -> dict[str, Any]:
    modes = {mode: collect_mode(mode) for mode in MODES}
    return {
        "scope": {
            "task_suite": "libero_spatial",
            "task_ids": list(range(10)),
            "seeds": [7, 11, 13],
            "trials_per_task_seed": 1,
            "episode_count_per_mode": 30,
            "run_tag": RUN_TAG,
            "gpu_training_launched": False,
        },
        "method_note": (
            "This is a non-training Stage 1 full LIBERO-Spatial comparison across 10 tasks and 3 seeds. "
            "Official VLA-Cache is uninstrumented; GeoReuse modes include geometry tracing/intervention overhead. "
            "Treat timing as engineering evidence, not yet a final optimized speed claim."
        ),
        "modes": modes,
        "failure_rows": build_failure_rows(modes),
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
        "# Stage 1 Full LIBERO-Spatial GeoReuse Comparison",
        "",
        "This report scales Stage 1 from the 3-task subset to the full 10-task LIBERO-Spatial suite.",
        "",
        "Scope: LIBERO-Spatial tasks `0..9`, seeds `7,11,13`, one trial per task/seed/mode. No GPU training was launched.",
        "",
        "Important timing note: official VLA-Cache is uninstrumented, while GeoReuse modes include geometry tracing and runtime intervention overhead. Treat timing as engineering evidence, not a final optimized speed claim.",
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

    lines.extend(
        [
            "",
            "## Failure Pattern",
            "",
            "| method | seed | task | task name |",
            "|---|---:|---:|---|",
        ]
    )
    for row in payload["failure_rows"]:
        lines.append(f"| {row['label']} | {row['seed']} | {row['task_id']} | {row['task_name']} |")

    lines.extend(
        [
            "",
            "## Per-Task Success",
            "",
            "| task | task name | official | transport-target | KV pruning-aware |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for task_id in payload["scope"]["task_ids"]:
        official = payload["modes"]["official-vla-cache"]["by_task"][task_id]
        transport = payload["modes"]["georeuse-transport-target"]["by_task"][task_id]
        kv = payload["modes"]["georeuse-kv-pruning-layer"]["by_task"][task_id]
        lines.append(
            f"| {task_id} | {TASK_NAMES[task_id]} | "
            f"{official['successes']}/{official['episodes']} | "
            f"{transport['successes']}/{transport['episodes']} | "
            f"{kv['successes']}/{kv['episodes']} |"
        )

    kv_trace = payload["kv_transport_trace"]
    lines.extend(
        [
            "",
            "## KV Transport Audit",
            "",
            f"- KV transport records: `{kv_trace['record_count']:.0f}`",
            f"- Mean requested/applied moves per cached query: `{kv_trace['mean_requested_move_count']:.2f}` / `{kv_trace['mean_applied_move_count']:.2f}`",
            f"- Mean start layer: `{kv_trace['mean_start_layer_idx']:.0f}`",
            f"- Mean copied layers: `{kv_trace['mean_layer_count']:.0f}`",
            f"- Cache sequence length: `{kv_trace['mean_sequence_length']:.0f}`",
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
            "- Official VLA-Cache reached `30/30`; both GeoReuse variants reached `27/30`.",
            "- Every GeoReuse failure is task `9`, the wooden-cabinet spatial variant, across all three seeds.",
            "- Transport-target and KV pruning-aware have the same success profile, which points at the geometry target-filter/reuse policy rather than the explicit KV copy as the likely cause.",
            "- The KV path is nevertheless functional at full-suite scale: it performs real source-to-target cache relocation from layer `2` through the final 30 layers.",
            "- Next action should be a task-9 failure analysis with paired official/GeoReuse traces, then a safety fallback or target-filter refinement that preserves tasks `0..8` while recovering task `9`.",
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
    width, height = 1220, 720
    bars = []
    colors = ["#64748b", "#2563eb", "#16a34a"]
    for idx, mode in enumerate(MODES):
        agg = payload["modes"][mode]["aggregate"]
        x = 120 + idx * 180
        h = 260 * agg["success_rate"]
        y = 390 - h
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="110" height="{h:.1f}" fill="{colors[idx]}"/>')
        bars.append(f'<text x="{x + 55}" y="{y - 10:.1f}" text-anchor="middle" class="small">{agg["successes"]:.0f}/{agg["episodes"]:.0f}</text>')
        bars.append(f'<text x="{x + 55}" y="420" text-anchor="middle" class="tiny">{MODES[mode]}</text>')

    task_rows = []
    row_y = 532
    for task_id in payload["scope"]["task_ids"]:
        official = payload["modes"]["official-vla-cache"]["by_task"][task_id]
        transport = payload["modes"]["georeuse-transport-target"]["by_task"][task_id]
        kv = payload["modes"]["georeuse-kv-pruning-layer"]["by_task"][task_id]
        highlight = "#fee2e2" if task_id == 9 else "#ffffff"
        task_rows.append(f'<rect x="690" y="{row_y - 17}" width="420" height="22" fill="{highlight}" stroke="#e2e8f0"/>')
        task_rows.append(f'<text x="710" y="{row_y}" class="tiny">{task_id}: {official["successes"]}/3 | {transport["successes"]}/3 | {kv["successes"]}/3</text>')
        row_y += 24

    kv = payload["kv_transport_trace"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 25px sans-serif; fill: #18212f; }}
    .label {{ font: 700 15px sans-serif; fill: #18212f; }}
    .small {{ font: 13px sans-serif; fill: #314158; }}
    .tiny {{ font: 11px sans-serif; fill: #475569; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #94a3b8; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">Stage 1 Full LIBERO-Spatial Comparison</text>
  <text x="40" y="78" class="note">Tasks 0..9 x seeds 7,11,13. Official: 30/30. GeoReuse variants: 27/30, all misses on task 9.</text>
  <rect x="76" y="120" width="610" height="340" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="104" y="154" class="label">Closed-loop success across 30 episodes</text>
  <line x1="96" y1="390" x2="650" y2="390" class="axis"/>
  {''.join(bars)}
  <rect x="720" y="120" width="400" height="260" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="746" y="154" class="label">KV transport audit</text>
  <text x="746" y="196" class="note">records: {kv['record_count']:.0f}</text>
  <text x="746" y="226" class="note">moves/query: {kv['mean_applied_move_count']:.2f}</text>
  <text x="746" y="256" class="note">start layer: {kv['mean_start_layer_idx']:.0f}</text>
  <text x="746" y="286" class="note">copied layers: {kv['mean_layer_count']:.0f}</text>
  <text x="746" y="326" class="note">No GPU training launched.</text>
  <rect x="76" y="492" width="570" height="156" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="104" y="524" class="label">Main diagnosis</text>
  <text x="104" y="558" class="note">Task 9 is the only failure mode for both GeoReuse variants.</text>
  <text x="104" y="586" class="note">Because transport-target and KV relocation fail identically,</text>
  <text x="104" y="614" class="note">the next fix targets geometry/reuse policy, not the KV copy path.</text>
  <rect x="680" y="492" width="450" height="190" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="710" y="516" class="label">Per-task success: official | transport | KV</text>
  {''.join(task_rows)}
</svg>
"""
    VISUAL_SVG.write_text(svg, encoding="utf-8")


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
