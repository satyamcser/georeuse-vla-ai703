#!/usr/bin/env python3
"""Generate the Stage 1 wrist-fallback recovery report."""

# ruff: noqa: E501, I001

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FULL_COMPARISON_JSON = ROOT / "analysis/stage1_georeuse_full_suite_comparison_20260930.json"
ABLATION_ROOT = ROOT / "artifacts/remote/stage1-task9-ablation"
FULL_FALLBACK_ROOT = ROOT / "artifacts/remote/stage1-georeuse-wrist-fallback-fullsuite"
REPORT_MD = ROOT / "analysis/stage1_wrist_fallback_recovery_20261001.md"
REPORT_JSON = ROOT / "analysis/stage1_wrist_fallback_recovery_20261001.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_wrist_fallback_recovery_20261001.svg"

METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)
SUCCESS_RE = re.compile(r"Success:\s+(?P<success>True|False)")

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


def avg(values: list[float]) -> float:
    return mean(values) if values else 0.0


def std(values: list[float]) -> float:
    return pstdev(values) if values else 0.0


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def parse_stdout(run_dir: Path) -> tuple[list[dict[str, float]], list[bool]]:
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    metrics = [
        {
            "average_step_ms": float(match.group("step_ms")),
            "control_frequency_hz": float(match.group("hz")),
            "reported_primary_reuse_pct": float(match.group("primary")),
            "reported_wrist_reuse_pct": float(match.group("wrist")),
        }
        for match in METRIC_RE.finditer(text)
    ]
    successes = [match.group("success") == "True" for match in SUCCESS_RE.finditer(text)]
    return metrics, successes


def load_subset_summary(run_dir: Path) -> dict[str, Any]:
    matches = sorted((run_dir / "logs").glob("*subset-summary.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one subset summary in {run_dir / 'logs'}, found {len(matches)}")
    return load_json(matches[0])


def collect_run_dirs(root: Path, mode: str) -> list[Path]:
    mode_root = root / mode
    run_dirs = sorted(path for path in mode_root.iterdir() if path.is_dir())
    if len(run_dirs) != 3:
        raise ValueError(f"Expected 3 seed runs for {mode}, found {len(run_dirs)}")
    return run_dirs


def summarize_episode_dirs(root: Path, mode: str) -> dict[str, Any]:
    episodes = []
    runs = []
    for run_dir in collect_run_dirs(root, mode):
        summary = load_subset_summary(run_dir)
        metrics, successes = parse_stdout(run_dir)
        task_ids = [int(task_id) for task_id in summary["task_ids"]]
        if len(metrics) != len(task_ids) or len(successes) != len(task_ids):
            raise ValueError(
                f"Episode count mismatch in {run_dir}: {len(metrics)} metrics, {len(successes)} successes, {len(task_ids)} tasks"
            )
        seed = int(summary["config"]["seed"])
        runs.append(
            {
                "run_dir": str(run_dir),
                "seed": seed,
                "successes": int(summary["total_successes"]),
                "episodes": int(summary["total_episodes"]),
                "success_rate": float(summary["success_rate"]),
            }
        )
        for task_id, metric, success in zip(task_ids, metrics, successes, strict=True):
            episodes.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "task_name": TASK_NAMES[task_id],
                    "success": success,
                    **metric,
                }
            )

    total_successes = sum(1 for episode in episodes if episode["success"])
    return {
        "mode": mode,
        "runs": sorted(runs, key=lambda run: run["seed"]),
        "episodes": sorted(episodes, key=lambda episode: (episode["seed"], episode["task_id"])),
        "aggregate": {
            "successes": total_successes,
            "episodes": len(episodes),
            "success_rate": total_successes / len(episodes),
            "mean_step_ms": avg([float(row["average_step_ms"]) for row in episodes]),
            "std_step_ms": std([float(row["average_step_ms"]) for row in episodes]),
            "mean_control_hz": avg([float(row["control_frequency_hz"]) for row in episodes]),
            "mean_primary_reuse_pct": avg(
                [float(row["reported_primary_reuse_pct"]) for row in episodes]
            ),
            "mean_wrist_reuse_pct": avg([float(row["reported_wrist_reuse_pct"]) for row in episodes]),
        },
        "by_task": summarize_by_task(episodes),
    }


def summarize_by_task(episodes: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    by_task: dict[int, list[dict[str, Any]]] = {}
    for episode in episodes:
        by_task.setdefault(int(episode["task_id"]), []).append(episode)
    return {
        task_id: {
            "task_name": TASK_NAMES[task_id],
            "successes": sum(1 for row in rows if row["success"]),
            "episodes": len(rows),
            "success_rate": sum(1 for row in rows if row["success"]) / len(rows),
            "mean_step_ms": avg([float(row["average_step_ms"]) for row in rows]),
            "mean_primary_reuse_pct": avg([float(row["reported_primary_reuse_pct"]) for row in rows]),
            "mean_wrist_reuse_pct": avg([float(row["reported_wrist_reuse_pct"]) for row in rows]),
        }
        for task_id, rows in sorted(by_task.items())
    }


def summarize_geometry(root: Path, mode: str) -> dict[str, dict[str, float]]:
    by_stream: dict[str, list[dict[str, Any]]] = {"primary": [], "wrist": []}
    for run_dir in collect_run_dirs(root, mode):
        for row in load_jsonl(run_dir / "vla_cache_same_frame_geometry_trace.jsonl"):
            if row.get("status") == "ok":
                by_stream[str(row["stream"])].append(row["geometry_join_summary"])

    result = {}
    for stream, rows in by_stream.items():
        result[stream] = {
            "record_count": float(len(rows)),
            "mean_post_attention_candidates": avg(
                [float(row["post_attention_candidate_count"]) for row in rows]
            ),
            "mean_same_token_reuse_count": avg([float(row["same_token_reuse_count"]) for row in rows]),
            "mean_transport_count": avg([float(row["transported_token_count"]) for row in rows]),
            "mean_recompute_count": avg([float(row["recompute_count"]) for row in rows]),
            "mean_reuse_rate": avg([float(row["reuse_rate"]) for row in rows]),
            "mean_transport_rate": avg([float(row["transport_rate"]) for row in rows]),
        }
    return result


def original_result(payload: dict[str, Any], mode: str) -> dict[str, Any]:
    mode_payload = payload["modes"][mode]
    task9 = mode_payload["by_task"]["9"]
    return {
        "label": mode_payload["label"],
        "successes": mode_payload["aggregate"]["successes"],
        "episodes": mode_payload["aggregate"]["episodes"],
        "success_rate": mode_payload["aggregate"]["success_rate"],
        "task9_successes": task9["successes"],
        "task9_episodes": task9["episodes"],
        "mean_step_ms": mode_payload["aggregate"]["mean_step_ms"],
        "mean_primary_reuse_pct": mode_payload["aggregate"]["mean_primary_reuse_pct"],
        "mean_wrist_reuse_pct": mode_payload["aggregate"]["mean_wrist_reuse_pct"],
    }


def build_payload() -> dict[str, Any]:
    full_comparison = load_json(FULL_COMPARISON_JSON)
    same_token = summarize_episode_dirs(ABLATION_ROOT, "same-token-filter")
    task9_wrist_fallback = summarize_episode_dirs(
        ABLATION_ROOT, "transport-target-filter-wrist-fallback"
    )
    full_wrist_fallback = summarize_episode_dirs(
        FULL_FALLBACK_ROOT, "transport-target-filter-wrist-fallback"
    )
    return {
        "scope": {
            "date": "2026-10-01",
            "suite": "LIBERO-Spatial",
            "task_ids": list(range(10)),
            "seeds": [7, 11, 13],
            "gpu_training_launched": False,
            "long_training_permission_required": True,
        },
        "baseline_full_suite": {
            "official-vla-cache": original_result(full_comparison, "official-vla-cache"),
            "georeuse-transport-target": original_result(
                full_comparison, "georeuse-transport-target"
            ),
            "georeuse-kv-pruning-layer": original_result(
                full_comparison, "georeuse-kv-pruning-layer"
            ),
        },
        "task9_ablations": {
            "same-token-filter": same_token,
            "transport-target-filter-wrist-fallback": task9_wrist_fallback,
        },
        "full_suite_recovery": {
            "transport-target-filter-wrist-fallback": full_wrist_fallback,
        },
        "geometry": {
            "same-token-filter-task9": summarize_geometry(ABLATION_ROOT, "same-token-filter"),
            "wrist-fallback-task9": summarize_geometry(
                ABLATION_ROOT, "transport-target-filter-wrist-fallback"
            ),
            "wrist-fallback-full-suite": summarize_geometry(
                FULL_FALLBACK_ROOT, "transport-target-filter-wrist-fallback"
            ),
        },
        "diagnosis": {
            "finding": "Task-9 failure is caused by wrist-stream over-filtering/reuse-policy risk, not by explicit KV transport.",
            "evidence": [
                "Original GeoReuse transport-target and KV-pruning full-suite runs both reached 27/30 and failed only task 9.",
                "Same-token-only task-9 ablation still failed 0/3, so moved-token transport was not sufficient to explain the failure.",
                "Preserving the official VLA-Cache wrist path while applying GeoReuse filtering to the primary stream recovered task 9 at 3/3.",
                "The same wrist-fallback mode recovered the full LIBERO-Spatial suite to 30/30.",
            ],
            "next_step": "Replace the static wrist fallback with a dynamic per-query wrist-risk policy based on geometry and interaction signals.",
        },
    }


def write_json(payload: dict[str, Any]) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(payload: dict[str, Any]) -> None:
    baseline = payload["baseline_full_suite"]
    task9_ablations = payload["task9_ablations"]
    full_recovery = payload["full_suite_recovery"]["transport-target-filter-wrist-fallback"]
    full_geom = payload["geometry"]["wrist-fallback-full-suite"]
    same_token = task9_ablations["same-token-filter"]
    wrist_task9 = task9_ablations["transport-target-filter-wrist-fallback"]

    lines = [
        "# Stage 1 Wrist-Fallback Recovery",
        "",
        "This report closes the first task-9 failure loop after the full LIBERO-Spatial comparison.",
        "",
        "Scope: LIBERO-Spatial tasks `0..9`, seeds `7,11,13`, one trial per task/seed. No GPU training was launched.",
        "",
        "## Result Ladder",
        "",
        "| experiment | scope | success | task 9 | mean step ms | primary reuse | wrist reuse |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("official-vla-cache", "georeuse-transport-target", "georeuse-kv-pruning-layer"):
        row = baseline[key]
        lines.append(
            f"| {row['label']} | full suite | {row['successes']}/{row['episodes']} | "
            f"{row['task9_successes']}/{row['task9_episodes']} | {row['mean_step_ms']:.2f} | "
            f"{row['mean_primary_reuse_pct']:.2f}% | {row['mean_wrist_reuse_pct']:.2f}% |"
        )
    for label, row in (
        ("Same-token-only GeoReuse", same_token),
        ("Primary GeoReuse + wrist fallback", wrist_task9),
    ):
        agg = row["aggregate"]
        task9 = row["by_task"][9]
        lines.append(
            f"| {label} | task 9 only | {agg['successes']}/{agg['episodes']} | "
            f"{task9['successes']}/{task9['episodes']} | {agg['mean_step_ms']:.2f} | "
            f"{agg['mean_primary_reuse_pct']:.2f}% | {agg['mean_wrist_reuse_pct']:.2f}% |"
        )
    agg = full_recovery["aggregate"]
    task9 = full_recovery["by_task"][9]
    lines.append(
        f"| Primary GeoReuse + wrist fallback | full suite | {agg['successes']}/{agg['episodes']} | "
        f"{task9['successes']}/{task9['episodes']} | {agg['mean_step_ms']:.2f} | "
        f"{agg['mean_primary_reuse_pct']:.2f}% | {agg['mean_wrist_reuse_pct']:.2f}% |"
    )

    lines.extend(
        [
            "",
            "## Per-Task Recovery",
            "",
            "| task | task name | original GeoReuse | wrist fallback |",
            "|---:|---|---:|---:|",
        ]
    )
    full_comparison = load_json(FULL_COMPARISON_JSON)
    for task_id in range(10):
        original_task = full_comparison["modes"]["georeuse-transport-target"]["by_task"][str(task_id)]
        recovered_task = full_recovery["by_task"][task_id]
        marker = " **" if task_id == 9 else ""
        lines.append(
            f"| {task_id}{marker} | {TASK_NAMES[task_id]} | "
            f"{original_task['successes']}/{original_task['episodes']} | "
            f"{recovered_task['successes']}/{recovered_task['episodes']} |"
        )

    lines.extend(
        [
            "",
            "## Geometry Check",
            "",
            "| run | stream | records | candidates | same-token | transported | recompute | reuse rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, streams in (
        ("same-token task 9", payload["geometry"]["same-token-filter-task9"]),
        ("wrist fallback task 9", payload["geometry"]["wrist-fallback-task9"]),
        ("wrist fallback full suite", full_geom),
    ):
        for stream in ("primary", "wrist"):
            row = streams[stream]
            lines.append(
                f"| {label} | {stream} | {row['record_count']:.0f} | "
                f"{row['mean_post_attention_candidates']:.2f} | "
                f"{row['mean_same_token_reuse_count']:.2f} | {row['mean_transport_count']:.2f} | "
                f"{row['mean_recompute_count']:.2f} | {100 * row['mean_reuse_rate']:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- Original GeoReuse did not fail broadly; it failed one physical corner case: task `9`, the wooden-cabinet placement variant.",
            "- Same-token-only filtering did not recover task `9` (`0/3`), so the issue is not just moved-token transport.",
            "- Preserving the official wrist-stream VLA-Cache path recovered task `9` (`3/3`) and the full suite (`30/30`).",
            "- The current wrist fallback is diagnostic and safety-oriented. It should become a dynamic per-query risk policy, not a permanent removal of wrist GeoReuse.",
            "",
            "## Artifacts",
            "",
            f"- task-9 ablation mirror: `{ABLATION_ROOT.relative_to(ROOT)}`",
            f"- full-suite recovery mirror: `{FULL_FALLBACK_ROOT.relative_to(ROOT)}`",
            f"- machine-readable summary: `{REPORT_JSON.relative_to(ROOT)}`",
            f"- visual summary: `{VISUAL_SVG.relative_to(ROOT)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_svg(payload: dict[str, Any]) -> None:
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    baseline = payload["baseline_full_suite"]
    same_token = payload["task9_ablations"]["same-token-filter"]
    wrist_task9 = payload["task9_ablations"]["transport-target-filter-wrist-fallback"]
    full_recovery = payload["full_suite_recovery"]["transport-target-filter-wrist-fallback"]

    bars = [
        ("Official", baseline["official-vla-cache"]["successes"], 30, "#475569"),
        ("GeoReuse", baseline["georeuse-transport-target"]["successes"], 30, "#2563eb"),
        ("KV-aware", baseline["georeuse-kv-pruning-layer"]["successes"], 30, "#16a34a"),
        ("Wrist fallback", full_recovery["aggregate"]["successes"], 30, "#0891b2"),
    ]
    bar_svg = []
    for idx, (label, successes, episodes, color) in enumerate(bars):
        x = 108 + idx * 142
        h = 260 * successes / episodes
        y = 392 - h
        bar_svg.append(f'<rect x="{x}" y="{y:.1f}" width="82" height="{h:.1f}" rx="2" fill="{color}"/>')
        bar_svg.append(f'<text x="{x + 41}" y="{y - 10:.1f}" text-anchor="middle" class="small">{successes}/{episodes}</text>')
        bar_svg.append(f'<text x="{x + 41}" y="424" text-anchor="middle" class="tiny">{label}</text>')

    task9_steps = [
        ("Original GeoReuse", baseline["georeuse-transport-target"]["task9_successes"], 3, "#bfdbfe"),
        ("Same-token only", same_token["aggregate"]["successes"], 3, "#fecaca"),
        ("Wrist fallback", wrist_task9["aggregate"]["successes"], 3, "#a7f3d0"),
    ]
    step_svg = []
    for idx, (label, successes, episodes, color) in enumerate(task9_steps):
        y = 190 + idx * 72
        w = 290 * successes / episodes
        step_svg.append(f'<rect x="746" y="{y}" width="290" height="32" fill="#e2e8f0"/>')
        step_svg.append(f'<rect x="746" y="{y}" width="{w:.1f}" height="32" fill="{color}"/>')
        step_svg.append(f'<text x="746" y="{y - 10}" class="small">{label}: {successes}/{episodes}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="660" viewBox="0 0 1180 660">
  <style>
    .title {{ font: 700 26px sans-serif; fill: #18212f; }}
    .label {{ font: 700 15px sans-serif; fill: #18212f; }}
    .small {{ font: 13px sans-serif; fill: #314158; }}
    .tiny {{ font: 11px sans-serif; fill: #475569; }}
    .note {{ font: 13px sans-serif; fill: #475569; }}
    .axis {{ stroke: #94a3b8; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <text x="42" y="50" class="title">Stage 1 Wrist-Fallback Recovery</text>
  <text x="42" y="80" class="note">GeoReuse recovered from 27/30 to 30/30 by preserving official wrist-cache behavior while keeping primary GeoReuse active.</text>
  <rect x="66" y="122" width="610" height="360" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="96" y="156" class="label">Full-suite LIBERO-Spatial success</text>
  <line x1="88" y1="392" x2="642" y2="392" class="axis"/>
  {''.join(bar_svg)}
  <rect x="706" y="122" width="400" height="256" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="738" y="156" class="label">Task-9 causal ablation</text>
  {''.join(step_svg)}
  <rect x="706" y="416" width="400" height="142" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="738" y="450" class="label">Diagnosis</text>
  <text x="738" y="486" class="note">Not a broad policy failure.</text>
  <text x="738" y="514" class="note">Not explained by KV transport alone.</text>
  <text x="738" y="542" class="note">Wrist stream needs dynamic risk gating next.</text>
  <rect x="66" y="520" width="610" height="70" fill="#ecfeff" stroke="#67e8f9"/>
  <text x="96" y="552" class="label">Current best Stage 1 behavior: 30/30 closed-loop success, no training launched.</text>
  <text x="96" y="578" class="note">This is a recovery/safety diagnostic, not the final dynamic GeoReuse scheduler.</text>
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
