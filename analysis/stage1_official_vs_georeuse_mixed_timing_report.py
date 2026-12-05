#!/usr/bin/env python3
"""Compare official VLA-Cache against GeoReuse on the mixed Stage 1 subset."""

# ruff: noqa: E501

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = ROOT / "artifacts/remote"
OFFICIAL_ROOT = REMOTE_ROOT / "stage1-official-vla-cache-mixed-profile-clean"
GEOREUSE_ROOT = REMOTE_ROOT / "stage1-kv-dynamic-wrist-risk-mixed-profile-correspondence-optimized"
OFFICIAL_MODE = "official-vla-cache"
GEOREUSE_MODE = "kv-transport-inline-filter-dynamic-wrist-risk"
REPORT_MD = ROOT / "analysis/stage1_official_vs_georeuse_mixed_timing_20261002.md"
REPORT_JSON = ROOT / "analysis/stage1_official_vs_georeuse_mixed_timing_20261002.json"
VISUAL_SVG = ROOT / "artifacts/visual_proofs/stage1_official_vs_georeuse_mixed_timing_20261002.svg"

TASK_IDS = [0, 1, 2, 9]
METRIC_RE = re.compile(
    r"Average time per step: (?P<step_ms>[0-9.]+) ms, "
    r"Control Frequency: (?P<hz>[0-9.]+) Hz, "
    r"Token Reusing Ratio \(Primary\): (?P<primary>[0-9.]+) %, , "
    r"Token Reusing Ratio \(Wrist\): (?P<wrist>[0-9.]+) %"
)
SUCCESS_RE = re.compile(r"Success:\s+(?P<success>True|False)")


def avg(values: list[float]) -> float:
    return mean(values) if values else 0.0


def std(values: list[float]) -> float:
    return pstdev(values) if values else 0.0


def seed_from_run_dir(run_dir: Path) -> int:
    match = re.search(r"seed-(\d+)", run_dir.name)
    if not match:
        raise ValueError(f"Could not parse seed from {run_dir}")
    return int(match.group(1))


def run_dirs(root: Path, mode: str) -> list[Path]:
    mode_root = root / mode
    runs = sorted(path for path in mode_root.iterdir() if path.is_dir())
    if len(runs) != 3:
        raise ValueError(f"Expected 3 run dirs in {mode_root}, found {len(runs)}")
    return runs


def parse_family(root: Path, mode: str, label: str) -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    for run_dir in run_dirs(root, mode):
        seed = seed_from_run_dir(run_dir)
        text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
        metrics = list(METRIC_RE.finditer(text))
        successes = list(SUCCESS_RE.finditer(text))
        if len(metrics) != len(TASK_IDS) or len(successes) != len(TASK_IDS):
            raise ValueError(
                f"Expected {len(TASK_IDS)} rows in {run_dir}, "
                f"found {len(metrics)} metrics and {len(successes)} successes"
            )
        for task_id, metric, success in zip(TASK_IDS, metrics, successes, strict=True):
            episodes.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "success": success.group("success") == "True",
                    "average_step_ms": float(metric.group("step_ms")),
                    "control_frequency_hz": float(metric.group("hz")),
                    "reported_primary_reuse_pct": float(metric.group("primary")),
                    "reported_wrist_reuse_pct": float(metric.group("wrist")),
                }
            )
    episodes = sorted(episodes, key=lambda row: (row["seed"], row["task_id"]))
    return {
        "label": label,
        "root": str(root),
        "mode": mode,
        "episodes": episodes,
        "aggregate": summarize_rows(episodes),
        "steady_state_excluding_task0": summarize_rows(
            [row for row in episodes if int(row["task_id"]) != 0]
        ),
        "by_task": {
            str(task_id): summarize_rows(
                [row for row in episodes if int(row["task_id"]) == task_id]
            )
            for task_id in TASK_IDS
        },
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    step_values = [float(row["average_step_ms"]) for row in rows]
    hz_values = [float(row["control_frequency_hz"]) for row in rows]
    return {
        "episodes": len(rows),
        "successes": sum(1 for row in rows if row["success"]),
        "success_rate": sum(1 for row in rows if row["success"]) / len(rows) if rows else 0.0,
        "mean_step_ms": avg(step_values),
        "median_step_ms": median(step_values) if step_values else 0.0,
        "std_step_ms": std(step_values),
        "mean_control_frequency_hz": avg(hz_values),
        "mean_primary_reuse_pct": avg([float(row["reported_primary_reuse_pct"]) for row in rows]),
        "mean_wrist_reuse_pct": avg([float(row["reported_wrist_reuse_pct"]) for row in rows]),
    }


def pct_change(before: float, after: float) -> float:
    return 100.0 * (after - before) / before if before else 0.0


def compare_summary(official: dict[str, Any], georeuse: dict[str, Any]) -> dict[str, float]:
    official_step = official["mean_step_ms"]
    georeuse_step = georeuse["mean_step_ms"]
    return {
        "official_mean_step_ms": official_step,
        "georeuse_mean_step_ms": georeuse_step,
        "delta_ms": georeuse_step - official_step,
        "delta_pct": pct_change(official_step, georeuse_step),
    }


def load_georeuse_profile() -> dict[str, Any]:
    path = ROOT / "analysis/stage1_correspondence_optimized_profile_20261002.json"
    return json.loads(path.read_text(encoding="utf-8"))


def build_payload() -> dict[str, Any]:
    official = parse_family(OFFICIAL_ROOT, OFFICIAL_MODE, "Official VLA-Cache")
    georeuse = parse_family(GEOREUSE_ROOT, GEOREUSE_MODE, "GeoReuse KV dynamic-risk")
    profile = load_georeuse_profile()
    return {
        "scope": {
            "date": "2026-10-02",
            "suite": "LIBERO-Spatial",
            "task_ids": TASK_IDS,
            "seeds": [7, 11, 13],
            "trials_per_task": 1,
            "official_host_gpu": "143.248.201.62 GPU 6",
            "georeuse_host_gpu": "143.248.201.62 GPU 7",
            "gpu_training_launched": False,
        },
        "official": official,
        "georeuse": georeuse,
        "comparison": {
            "all_episodes": compare_summary(official["aggregate"], georeuse["aggregate"]),
            "steady_state_excluding_task0": compare_summary(
                official["steady_state_excluding_task0"],
                georeuse["steady_state_excluding_task0"],
            ),
        },
        "georeuse_overhead": profile["comparisons"],
        "finding": {
            "summary": "Official VLA-Cache and GeoReuse both reached 12/12 on the mixed subset; GeoReuse was slightly lower in mean step time in this short profile.",
            "caution": "Official and GeoReuse were run sequentially on separate physical GPUs on the same host, so this is promising profile evidence rather than a final latency claim.",
            "next_step": "Rerun the pair with a stricter controlled timing protocol after the action-count cache optimization is included in a GeoReuse profile.",
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    official = payload["official"]
    georeuse = payload["georeuse"]
    cmp_all = payload["comparison"]["all_episodes"]
    cmp_steady = payload["comparison"]["steady_state_excluding_task0"]
    rows = [
        "| metric | official VLA-Cache | GeoReuse KV dynamic-risk | delta |",
        "|---|---:|---:|---:|",
        f"| success | {official['aggregate']['successes']}/{official['aggregate']['episodes']} | {georeuse['aggregate']['successes']}/{georeuse['aggregate']['episodes']} | 0 |",
        f"| mean step ms, all episodes | {official['aggregate']['mean_step_ms']:.2f} | {georeuse['aggregate']['mean_step_ms']:.2f} | {cmp_all['delta_ms']:+.2f} ms ({cmp_all['delta_pct']:+.1f}%) |",
        f"| mean step ms, excluding task 0 | {official['steady_state_excluding_task0']['mean_step_ms']:.2f} | {georeuse['steady_state_excluding_task0']['mean_step_ms']:.2f} | {cmp_steady['delta_ms']:+.2f} ms ({cmp_steady['delta_pct']:+.1f}%) |",
        f"| primary reuse | {official['aggregate']['mean_primary_reuse_pct']:.2f}% | {georeuse['aggregate']['mean_primary_reuse_pct']:.2f}% | {georeuse['aggregate']['mean_primary_reuse_pct'] - official['aggregate']['mean_primary_reuse_pct']:+.2f} pp |",
        f"| wrist reuse | {official['aggregate']['mean_wrist_reuse_pct']:.2f}% | {georeuse['aggregate']['mean_wrist_reuse_pct']:.2f}% | {georeuse['aggregate']['mean_wrist_reuse_pct'] - official['aggregate']['mean_wrist_reuse_pct']:+.2f} pp |",
    ]
    by_task = [
        "| task | official mean step ms | GeoReuse mean step ms | success official / GeoReuse |",
        "|---:|---:|---:|---:|",
        *[
            (
                f"| {task_id} | "
                f"{official['by_task'][str(task_id)]['mean_step_ms']:.2f} | "
                f"{georeuse['by_task'][str(task_id)]['mean_step_ms']:.2f} | "
                f"{official['by_task'][str(task_id)]['successes']}/{official['by_task'][str(task_id)]['episodes']} / "
                f"{georeuse['by_task'][str(task_id)]['successes']}/{georeuse['by_task'][str(task_id)]['episodes']} |"
            )
            for task_id in TASK_IDS
        ],
    ]
    overhead = payload["georeuse_overhead"]
    return "\n".join(
        [
            "# Stage 1 Official VLA-Cache vs GeoReuse Mixed Timing",
            "",
            "Date: 2026-10-02",
            "",
            "## Scope",
            "",
            "- Suite: LIBERO-Spatial.",
            "- Tasks: `0, 1, 2, 9`; seeds `7, 11, 13`; one trial per task/seed.",
            "- Official baseline: `georeuse-cache-mode off`, official VLA-Cache enabled, trace detail disabled.",
            "- GeoReuse: `kv-transport-inline-filter-dynamic-wrist-risk`, correspondence-optimized profile.",
            "- Official run: `143.248.201.62`, physical GPU `6`.",
            "- GeoReuse run: `143.248.201.62`, physical GPU `7`.",
            "- No GPU training was launched; no other users' processes were killed, stopped, or modified.",
            "",
            "## Result",
            "",
            *rows,
            "",
            "Task breakdown:",
            "",
            *by_task,
            "",
            "## GeoReuse Overhead Context",
            "",
            f"- Correspondence bucket: `{overhead['correspondence_ms']['before_mean_ms']:.2f}` -> `{overhead['correspondence_ms']['after_mean_ms']:.2f} ms/query` versus the previous batched-capture profile.",
            f"- Geometry join bucket: `{overhead['geometry_join_ms']['after_mean_ms']:.2f} ms/query` in the correspondence-optimized profile.",
            f"- Before-get-action GeoReuse measured overhead: `{overhead['before_get_action_ms']['after_mean_ms']:.2f} ms/query`.",
            "",
            "## Interpretation",
            "",
            "- This is promising: GeoReuse matched official VLA-Cache success at `12/12` and was slightly lower in this short timing profile.",
            "- The stricter steady-state view excluding task 0 is also lower for GeoReuse in this run.",
            "- This is not yet a final latency claim because official and GeoReuse used separate physical GPUs and the host was shared.",
            "- Next, rerun GeoReuse after the action-count cache optimization, then do a stricter paired timing protocol on the same selected GPU/window.",
            "",
        ]
    )


def render_svg(payload: dict[str, Any]) -> str:
    official = payload["official"]
    georeuse = payload["georeuse"]
    bars = [
        ("official all", official["aggregate"]["mean_step_ms"], "#8a6f4d"),
        ("GeoReuse all", georeuse["aggregate"]["mean_step_ms"], "#4d7c8a"),
        ("official steady", official["steady_state_excluding_task0"]["mean_step_ms"], "#9a5d5d"),
        ("GeoReuse steady", georeuse["steady_state_excluding_task0"]["mean_step_ms"], "#5f7f3b"),
    ]
    max_value = max(value for _, value, _ in bars)
    chart_x = 180
    chart_w = 500
    rows = []
    for idx, (label, value, color) in enumerate(bars):
        y = 95 + idx * 42
        bar_w = int(chart_w * value / max_value) if max_value else 0
        rows.append(
            f'<text x="28" y="{y + 18}" font-size="14" fill="#222">{label}</text>'
            f'<rect x="{chart_x}" y="{y}" width="{bar_w}" height="26" rx="3" fill="{color}"/>'
            f'<text x="{chart_x + bar_w + 8}" y="{y + 18}" font-size="13" fill="#222">{value:.2f} ms</text>'
        )
    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="310" viewBox="0 0 760 310">',
            '<rect width="760" height="310" fill="#fbfaf7"/>',
            '<text x="28" y="38" font-size="23" font-weight="700" fill="#1d2b2a">Official VLA-Cache vs GeoReuse</text>',
            '<text x="28" y="64" font-size="14" fill="#4a5552">Mixed LIBERO-Spatial subset; both methods reached 12/12 success</text>',
            *rows,
            '<text x="28" y="286" font-size="13" fill="#4a5552">Short shared-host profile; not a final latency claim.</text>',
            "</svg>",
        ]
    )


def main() -> None:
    payload = build_payload()
    REPORT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    VISUAL_SVG.parent.mkdir(parents=True, exist_ok=True)
    VISUAL_SVG.write_text(render_svg(payload), encoding="utf-8")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {REPORT_JSON}")
    print(f"Wrote {VISUAL_SVG}")


if __name__ == "__main__":
    main()
