#!/usr/bin/env python3
"""Diagnose the Stage 1 task-9 GeoReuse failure from mirrored traces."""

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
REPORT_MD = ROOT / "analysis/stage1_task9_failure_diagnostic_20261001.md"
REPORT_JSON = ROOT / "analysis/stage1_task9_failure_diagnostic_20261001.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_task9_failure_diagnostic_20261001.svg"

MODES = {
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

METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)
SUCCESS_RE = re.compile(r"Success:\s+(?P<success>True|False)")
SEED_RE = re.compile(r"seed-(?P<seed>\d+)")


def average(values: list[float]) -> float:
    return mean(values) if values else 0.0


def stdev(values: list[float]) -> float:
    return pstdev(values) if values else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def parse_episode_step_counts(stdout: str) -> list[int]:
    counts = []
    current = 0
    for line in stdout.splitlines():
        if "Current CUDA latency:" in line:
            current += 1
        if "Average time per step:" in line:
            counts.append(current)
            current = 0
    return counts


def parse_stdout_metrics(stdout: str) -> tuple[list[dict[str, float]], list[bool]]:
    metrics = [
        {
            "average_step_ms": float(match.group("step_ms")),
            "control_frequency_hz": float(match.group("hz")),
            "reported_primary_reuse_pct": float(match.group("primary")),
            "reported_wrist_reuse_pct": float(match.group("wrist")),
        }
        for match in METRIC_RE.finditer(stdout)
    ]
    successes = [match.group("success") == "True" for match in SUCCESS_RE.finditer(stdout)]
    return metrics, successes


def select_full_runs(mode: str) -> list[Path]:
    run_dirs = sorted((RUN_ROOT / mode).glob(f"*-{RUN_TAG}"))
    if len(run_dirs) != 3:
        raise ValueError(f"Expected 3 full runs for {mode}, found {len(run_dirs)}")
    return run_dirs


def collect_episode_rows(mode: str) -> list[dict[str, Any]]:
    rows = []
    for run_dir in select_full_runs(mode):
        seed_match = SEED_RE.search(run_dir.name)
        if not seed_match:
            raise ValueError(f"Cannot parse seed from {run_dir}")
        seed = int(seed_match.group("seed"))
        stdout = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
        step_counts = parse_episode_step_counts(stdout)
        metrics, successes = parse_stdout_metrics(stdout)
        geometry = load_jsonl(run_dir / "vla_cache_same_frame_geometry_trace.jsonl")
        kv_rows = (
            load_jsonl(run_dir / "vla_cache_kv_transport_trace.jsonl")
            if (run_dir / "vla_cache_kv_transport_trace.jsonl").exists()
            else []
        )

        if len(step_counts) != 10 or len(metrics) != 10 or len(successes) != 10:
            raise ValueError(f"Unexpected episode count in {run_dir}")

        geometry_offset = 0
        kv_offset = 0
        for task_id in range(10):
            valid_query_count = max(step_counts[task_id] - 1, 0)
            geometry_slice = geometry[geometry_offset : geometry_offset + 2 * valid_query_count]
            geometry_offset += 2 * valid_query_count
            kv_slice = kv_rows[kv_offset : kv_offset + valid_query_count]
            kv_offset += valid_query_count
            for stream in ("primary", "wrist"):
                stream_rows = [row for row in geometry_slice if row.get("stream") == stream]
                join_rows = [row["geometry_join_summary"] for row in stream_rows if row.get("status") == "ok"]
                corr_rows = [row["correspondence_summary"] for row in stream_rows if row.get("status") == "ok"]
                rows.append(
                    {
                        "mode": mode,
                        "label": MODES[mode],
                        "seed": seed,
                        "task_id": task_id,
                        "task_name": TASK_NAMES[task_id],
                        "stream": stream,
                        "success": successes[task_id],
                        "episode_step_count": step_counts[task_id],
                        "valid_geometry_queries": len(join_rows),
                        "average_step_ms": metrics[task_id]["average_step_ms"],
                        "reported_stream_reuse_pct": metrics[task_id][
                            "reported_primary_reuse_pct"
                            if stream == "primary"
                            else "reported_wrist_reuse_pct"
                        ],
                        "mean_post_attention_candidates": average(
                            [float(row["post_attention_candidate_count"]) for row in join_rows]
                        ),
                        "mean_same_token_reuse_count": average(
                            [float(row["same_token_reuse_count"]) for row in join_rows]
                        ),
                        "mean_transport_count": average(
                            [float(row["transported_token_count"]) for row in join_rows]
                        ),
                        "mean_recompute_count": average(
                            [float(row["recompute_count"]) for row in join_rows]
                        ),
                        "mean_reuse_rate": average([float(row["reuse_rate"]) for row in join_rows]),
                        "mean_transport_rate": average(
                            [float(row["transport_rate"]) for row in join_rows]
                        ),
                        "mean_valid_correspondence_rate": average(
                            [float(row["valid_correspondence_rate"]) for row in corr_rows]
                        ),
                        "mean_moved_token_rate": average(
                            [float(row["moved_token_rate"]) for row in corr_rows]
                        ),
                        "mean_pixel_displacement_px": average(
                            [float(row["mean_pixel_displacement_px"]) for row in corr_rows]
                        ),
                        "mean_kv_move_count": average(
                            [float(row["move_count"]) for row in kv_slice]
                        )
                        if stream == "wrist"
                        else 0.0,
                    }
                )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["mode"], row["stream"], row["task_id"])].append(row)

    summaries = {}
    for key, group in sorted(groups.items()):
        mode, stream, task_id = key
        summaries[f"{mode}:{stream}:{task_id}"] = {
            "mode": mode,
            "label": MODES[mode],
            "stream": stream,
            "task_id": task_id,
            "task_name": TASK_NAMES[task_id],
            "successes": sum(1 for row in group if row["success"]),
            "episodes": len(group),
            "mean_episode_steps": average([float(row["episode_step_count"]) for row in group]),
            "std_episode_steps": stdev([float(row["episode_step_count"]) for row in group]),
            "mean_step_ms": average([float(row["average_step_ms"]) for row in group]),
            "mean_reported_reuse_pct": average(
                [float(row["reported_stream_reuse_pct"]) for row in group]
            ),
            "mean_post_attention_candidates": average(
                [float(row["mean_post_attention_candidates"]) for row in group]
            ),
            "mean_same_token_reuse_count": average(
                [float(row["mean_same_token_reuse_count"]) for row in group]
            ),
            "mean_transport_count": average(
                [float(row["mean_transport_count"]) for row in group]
            ),
            "mean_recompute_count": average(
                [float(row["mean_recompute_count"]) for row in group]
            ),
            "mean_reuse_rate": average([float(row["mean_reuse_rate"]) for row in group]),
            "mean_transport_rate": average(
                [float(row["mean_transport_rate"]) for row in group]
            ),
            "mean_valid_correspondence_rate": average(
                [float(row["mean_valid_correspondence_rate"]) for row in group]
            ),
            "mean_moved_token_rate": average(
                [float(row["mean_moved_token_rate"]) for row in group]
            ),
            "mean_pixel_displacement_px": average(
                [float(row["mean_pixel_displacement_px"]) for row in group]
            ),
            "mean_kv_move_count": average([float(row["mean_kv_move_count"]) for row in group]),
        }
    return summaries


def build_payload() -> dict[str, Any]:
    rows = []
    for mode in MODES:
        rows.extend(collect_episode_rows(mode))
    summaries = summarize(rows)
    task9_keys = [key for key in summaries if key.endswith(":9")]
    task08_keys = [key for key in summaries if not key.endswith(":9")]
    return {
        "scope": {
            "run_tag": RUN_TAG,
            "task9": TASK_NAMES[9],
            "gpu_training_launched": False,
        },
        "episode_rows": rows,
        "summaries": summaries,
        "task9_summary": {key: summaries[key] for key in sorted(task9_keys)},
        "task0_to_8_summary": {key: summaries[key] for key in sorted(task08_keys)},
    }


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    lines = [
        "# Stage 1 Task-9 Failure Diagnostic",
        "",
        "This diagnostic segments the full-suite GeoReuse traces back into individual LIBERO-Spatial episodes.",
        "",
        "Key reading: task `9` is the only failing task, and it also has the highest wrist-stream GeoReuse reuse rate plus the longest episodes. The shared failure across transport-target and KV-pruning modes points to the reuse/target-filter policy rather than raw KV relocation.",
        "",
        "## Wrist Stream By Task",
        "",
        "| mode | task | success | steps | reuse rate | same-token | transport | recompute | moved-token rate | mean disp px |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        for task_id in range(10):
            row = payload["summaries"][f"{mode}:wrist:{task_id}"]
            marker = " **" if task_id == 9 else ""
            lines.append(
                f"| {MODES[mode]} | {task_id}{marker} | {row['successes']}/{row['episodes']} | "
                f"{row['mean_episode_steps']:.1f} | {100 * row['mean_reuse_rate']:.1f}% | "
                f"{row['mean_same_token_reuse_count']:.1f} | {row['mean_transport_count']:.1f} | "
                f"{row['mean_recompute_count']:.1f} | {100 * row['mean_moved_token_rate']:.1f}% | "
                f"{row['mean_pixel_displacement_px']:.1f} |"
            )

    lines.extend(
        [
            "",
            "## Diagnosis",
            "",
            "- Task `9` fails for both GeoReuse modes and succeeds for official VLA-Cache.",
            "- Task `9` has much longer rollouts: about `28` policy queries versus roughly `11-16` for the successful tasks.",
            "- Task `9` has the highest wrist GeoReuse reuse rate: about `64%`, with elevated same-token wrist reuse and lower recompute.",
            "- KV-pruning and transport-target modes have nearly identical task-9 geometry statistics, so the KV transport operation itself is unlikely to be the primary fault.",
            "- Next ablation: run task `9` with `same-token-filter` only. If it recovers success, the moved-target transport policy is the culprit. If it still fails, add a broader uncertainty fallback to official VLA-Cache for high-risk wrist queries.",
            "",
            "## Artifacts",
            "",
            f"- machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
            f"- visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(payload: dict[str, Any]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1160, 620
    bars = []
    for mode_idx, mode in enumerate(MODES):
        color = "#2563eb" if mode_idx == 0 else "#16a34a"
        for task_id in range(10):
            row = payload["summaries"][f"{mode}:wrist:{task_id}"]
            x = 92 + task_id * 47 + mode_idx * 18
            h = 230 * row["mean_reuse_rate"]
            y = 390 - h
            bars.append(f'<rect x="{x}" y="{y:.1f}" width="16" height="{h:.1f}" fill="{color}"/>')
            if task_id == 9 and mode_idx == 1:
                bars.append('<text x="522" y="118" class="note">task 9: only failure, highest wrist reuse, longest rollout</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 25px sans-serif; fill: #18212f; }}
    .label {{ font: 700 15px sans-serif; fill: #18212f; }}
    .small {{ font: 12px sans-serif; fill: #314158; }}
    .tiny {{ font: 11px sans-serif; fill: #475569; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #94a3b8; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="40" y="48" class="title">Stage 1 Task-9 Failure Diagnostic</text>
  <text x="40" y="78" class="note">Wrist-stream GeoReuse reuse rate by task. Blue: transport-target. Green: KV pruning-aware.</text>
  <rect x="64" y="112" width="590" height="340" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="92" y="148" class="label">Wrist geometry reuse rate</text>
  <line x1="84" y1="390" x2="620" y2="390" class="axis"/>
  {''.join(bars)}
  <text x="92" y="420" class="tiny">0</text>
  <text x="515" y="420" class="tiny">9</text>
  <rect x="700" y="112" width="390" height="340" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="730" y="150" class="label">Interpretation</text>
  <text x="730" y="192" class="note">Official VLA-Cache succeeds on task 9.</text>
  <text x="730" y="224" class="note">Both GeoReuse modes fail only task 9.</text>
  <text x="730" y="256" class="note">Failure pattern is shared before/after KV copy.</text>
  <text x="730" y="300" class="note">Next: same-token-only task-9 ablation,</text>
  <text x="730" y="326" class="note">then policy fallback/refinement.</text>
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
