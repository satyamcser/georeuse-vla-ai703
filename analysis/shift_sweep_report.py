#!/usr/bin/env python3
"""Summarize the camera-shift size sweep (engineering run, not certification).

Case directories: case-NN-s<seed>-<shift|yaw>-<value>-<full|official|georeuse>.
Per (condition, arm): task success with 95% Wilson intervals; geometry-unsafe share of
VLA-Cache's final reused tokens at the first shifted query (primary and wrist); warmed
outer get_action latency, and per-seed paired latency deltas between arms.

Usage: shift_sweep_report.py <mirrored_run_root> <out_dir> [--chart]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shift_capture_report import add, blank, finish, split_episodes  # noqa: E402

CASE_RE = re.compile(r"case-(\d+)-s(\d+)-(shift|yaw)-([0-9.]+)-(full|official|georeuse)$")
ARMS = ("full", "official", "georeuse")
ARM_LABEL = {"full": "Full inference", "official": "VLA-Cache", "georeuse": "GeoReuse"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def cond_key(kind: str, value: str) -> str:
    v = float(value)
    return f"yaw {v:g}°" if kind == "yaw" else ("no shift" if v == 0 else f"{round(v * 100):g} cm")


def case_summary(d: Path) -> dict:
    m = CASE_RE.match(d.name)
    out = {"case": d.name, "seed": int(m[2]), "kind": m[3], "value": float(m[4]), "arm": m[5],
           "condition": cond_key(m[3], m[4]), "exit_code": int((d / "exit_code.txt").read_text())}
    logs = [p for p in (d / "logs").glob("EVAL-*.txt")]
    successes = []
    if logs:
        successes = [line.strip() == "Success: True" for line in logs[0].read_text().splitlines()
                     if line.startswith("Success:")]
    out.update(episodes=len(successes), successes=sum(successes), episode_success=successes)
    shifts = [json.loads(x) for x in (d / "shift.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "shift.jsonl").exists() else []
    out["shift_events"] = len(shifts)
    first = {s["env_index"]: s["first_shifted_query"] for s in shifts}
    geo = d / "geometry.jsonl"
    recs = [json.loads(x) for x in geo.read_text().splitlines() if x.strip()] if geo.exists() else []
    recs = [r for r in recs if r.get("status") == "ok"]
    at, other = {"primary": blank(), "wrist": blank()}, {"primary": blank(), "wrist": blank()}
    for env_index, ep in enumerate(split_episodes(recs)):
        for r in ep:
            add((at if r["query_index"] == first.get(env_index) else other)[r["stream"]],
                r["geometry_join_summary"])
    out["first_shifted_query_join"] = {k: finish(v) for k, v in at.items()}
    out["other_query_join"] = {k: finish(v) for k, v in other.items()}
    t = d / "query_timing.jsonl"
    rows = [json.loads(x) for x in t.read_text().splitlines() if x.strip()] if t.exists() else []
    warmed = [r["elapsed_ms"] for r in rows if not r["excluded_warmup"]]
    # Rollout fingerprint: geometry trace bytes when present, else per-episode query counts
    # and success. Identical fingerprints across seeds mean the seed did not change the rollout.
    fp = hashlib.sha256(geo.read_bytes()).hexdigest() if geo.exists() else json.dumps(
        [sorted({(r["env_index"], sum(1 for q in rows if q["env_index"] == r["env_index"]))
                 for r in rows}), successes])
    out["rollout_fingerprint"] = fp
    out["warmed_queries"] = len(warmed)
    out["warmed_mean_ms"] = mean(warmed) if warmed else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--chart", action="store_true")
    a = ap.parse_args()
    cases = [case_summary(d) for d in sorted(a.run_root.iterdir())
             if CASE_RE.match(d.name) and (d / "exit_code.txt").exists()]
    conds = []
    for c in sorted(cases, key=lambda c: (c["kind"] == "yaw", c["value"])):
        if c["condition"] not in conds:
            conds.append(c["condition"])
    table = []
    for cond in conds:
        for arm in ARMS:
            cs = [c for c in cases if c["condition"] == cond and c["arm"] == arm]
            if not cs:
                continue
            k, n = sum(c["successes"] for c in cs), sum(c["episodes"] for c in cs)
            distinct = {}
            for c in cs:
                distinct.setdefault(c["rollout_fingerprint"], c)
            kd = sum(c["successes"] for c in distinct.values())
            nd = sum(c["episodes"] for c in distinct.values())
            lo, hi = wilson(kd, nd)
            row = {"condition": cond, "arm": arm, "cases": len(cs),
                   "failed_cases": sum(c["exit_code"] != 0 for c in cs),
                   "successes": k, "episodes": n,
                   "distinct_rollouts": len(distinct), "distinct_successes": kd,
                   "distinct_episodes": nd, "success_rate": kd / nd if nd else None,
                   "wilson95": [lo, hi]}
            for stream in ("primary", "wrist"):
                u = sum(c["first_shifted_query_join"][stream]["unsafe"] for c in cs)
                t = sum(c["first_shifted_query_join"][stream]["candidates"] for c in cs)
                row[f"{stream}_unsafe_first_shifted"] = [u, t, u / t if t else None]
            ms = [c["warmed_mean_ms"] for c in cs if c["warmed_mean_ms"] is not None]
            row["warmed_mean_ms_of_cases"] = mean(ms) if ms else None
            table.append(row)
    paired = {}
    for cond in conds:
        for x, y in (("official", "full"), ("georeuse", "official"), ("georeuse", "full")):
            deltas = []
            for seed in sorted({c["seed"] for c in cases}):
                cx = [c for c in cases if c["condition"] == cond and c["arm"] == x and c["seed"] == seed]
                cy = [c for c in cases if c["condition"] == cond and c["arm"] == y and c["seed"] == seed]
                if cx and cy and cx[0]["warmed_mean_ms"] and cy[0]["warmed_mean_ms"]:
                    deltas.append(cx[0]["warmed_mean_ms"] - cy[0]["warmed_mean_ms"])
            if deltas:
                paired[f"{cond}: {x} - {y}"] = {"seeds": len(deltas), "mean_ms": mean(deltas),
                                                "median_ms": median(deltas), "deltas_ms": deltas}
    pooled = {}
    for arm in (*ARMS, "all"):
        rows = [r for r in table if arm in ("all", r["arm"])]
        shifted = [r for r in rows if r["condition"] != "no shift"]
        for label, rs in (("all conditions", rows), ("shifted only", shifted)):
            kd = sum(r["distinct_successes"] for r in rs)
            nd = sum(r["distinct_episodes"] for r in rs)
            ms = [r["warmed_mean_ms_of_cases"] for r in rs if r["warmed_mean_ms_of_cases"] is not None]
            pooled[f"{arm}, {label}"] = {"distinct_successes": kd, "distinct_episodes": nd,
                                         "wilson95": list(wilson(kd, nd)),
                                         "mean_of_condition_means_ms": mean(ms) if ms else None}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"label": "Camera-shift size sweep, engineering run, not certification",
               "run_root": str(a.run_root), "summary": table, "pooled": pooled, "paired_latency": paired, "cases": cases}
    (a.out_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# Camera-shift size sweep", "",
             "**Engineering run, not certification.** One shift per episode after query 1, persisting. "
             "Tasks 0/1/2/9, seeds 7/11/13.", "",
             "Success and Wilson intervals count distinct rollouts: seeds that reproduced a "
             "byte-identical rollout are counted once.", "",
             "| Condition | Arm | Success (all runs) | Distinct episodes | 95% Wilson (distinct) | Primary unsafe at first shifted query | "
             "Wrist unsafe | Warmed mean ms |", "|---|---|---:|---:|---:|---:|---:|---:|"]

    def fmt(v):
        return "-" if not v[1] else f"{v[0]}/{v[1]} ({100 * v[2]:.1f}%)"
    for r in table:
        ms = "-" if r["warmed_mean_ms_of_cases"] is None else f"{r['warmed_mean_ms_of_cases']:.1f}"
        lines.append(f"| {r['condition']} | {ARM_LABEL[r['arm']]} | {r['successes']}/{r['episodes']} | "
                     f"{r['distinct_successes']}/{r['distinct_episodes']} | "
                     f"{100 * r['wilson95'][0]:.0f}–{100 * r['wilson95'][1]:.0f}% | "
                     f"{fmt(r['primary_unsafe_first_shifted'])} | {fmt(r['wrist_unsafe_first_shifted'])} | {ms} |")
    lines += ["", "| Pooled | Distinct success | 95% Wilson | Mean of condition means (ms) |",
              "|---|---:|---:|---:|"]
    for k, v in pooled.items():
        ms = "-" if v["mean_of_condition_means_ms"] is None else f"{v['mean_of_condition_means_ms']:.1f}"
        lines.append(f"| {k} | {v['distinct_successes']}/{v['distinct_episodes']} | "
                     f"{100 * v['wilson95'][0]:.0f}–{100 * v['wilson95'][1]:.0f}% | {ms} |")
    lines += ["", "Latency pairs below are timing repeats of identical rollouts (one per seed), "
              "on a host at 1-minute load about 87 on 64 cores.", "",
              "| Paired by seed | Seeds | Mean ms | Median ms |", "|---|---:|---:|---:|"]
    for k, v in paired.items():
        lines.append(f"| {k} | {v['seeds']} | {v['mean_ms']:+.2f} | {v['median_ms']:+.2f} |")
    failed = [c["case"] for c in cases if c["exit_code"] != 0]
    if failed:
        lines += ["", "Failed cases: " + ", ".join(failed)]
    (a.out_dir / "result.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if a.chart:
        chart(table, conds, a.out_dir / "shift_sweep_chart.png")
    return 0


def chart(table, conds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"full": "#7A8794", "official": "#3F6587", "georeuse": "#0B7A6D"}
    ink, bg, grid = "#22313F", "#F8FBFF", "#D8E0E8"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.84, 3.63), dpi=200,
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor(bg)
    w = 0.26
    for j, arm in enumerate(ARMS):
        xs, ys, lo, hi = [], [], [], []
        for i, cond in enumerate(conds):
            r = next((r for r in table if r["condition"] == cond and r["arm"] == arm), None)
            if r is None or not r["episodes"]:
                continue
            xs.append(i + (j - 1) * w)
            ys.append(100 * r["success_rate"])
            lo.append(max(0.0, 100 * (r["success_rate"] - r["wilson95"][0])))
            hi.append(max(0.0, 100 * (r["wilson95"][1] - r["success_rate"])))
        ax1.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=colors[arm], ms=5, capsize=2, lw=1.2,
                     label=ARM_LABEL[arm])
    ax1.set_title("Task success, distinct episodes (95% Wilson)", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Success (%)")
    for i, cond in enumerate(conds):
        ns = [r["distinct_episodes"] for r in table if r["condition"] == cond]
        ax1.text(i, 2, f"n={ns[0] if ns else 0} per arm", ha="center", fontsize=7, color="#6B7885")
    ax2.set_title("VLA-Cache primary reuse geometry-unsafe\nat first shifted query", fontsize=9,
                  fontweight="bold")
    vals = []
    for cond in conds:
        r = next((r for r in table if r["condition"] == cond and r["arm"] == "official"), None)
        v = r["primary_unsafe_first_shifted"] if r else [0, 0, None]
        vals.append(v)
    ax2.bar(range(len(conds)), [100 * (v[2] or 0) for v in vals], color=colors["official"], width=0.6)
    for i, v in enumerate(vals):
        if v[1]:
            ax2.text(i, 100 * v[2] + 2, f"{100 * v[2]:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Unsafe (%)")
    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, fontsize=8)
        ax.yaxis.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ax1.legend(handles=[Patch(color=colors[a], label=ARM_LABEL[a]) for a in ARMS], loc="lower left",
               bbox_to_anchor=(0.0, 0.06), frameon=False, fontsize=7.5, ncol=3)
    fig.tight_layout()
    fig.savefig(path, facecolor=bg)


if __name__ == "__main__":
    raise SystemExit(main())
