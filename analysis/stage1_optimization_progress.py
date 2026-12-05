"""Assemble validated paired reports without rerunning experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = (
    ("Initial instrumented", "stage1-official-georeuse-paired-20261003-host80-gpu0-min23g"),
    ("Selection optimization",
     "stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-selection-opt"),
    ("Production baseline",
     "stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-production-notrace"),
    ("KV copies / mapping", "stage1-paired-20261003-host80-gpu0-kv-copy-selection-opt"),
    ("Scalar finite checks", "stage1-paired-20261003-host80-gpu0-scalar-finite-opt"),
    ("Private depth buffer", "stage1-paired-20261003-host80-gpu0-private-depth-buffer"),
    ("SE3 finite validation", "stage1-paired-20261003-host80-gpu0-se3-finite-validation"),
)


def report_row(path, label):
    payload = json.loads(path.read_text())
    if payload.get("complete") is not True or len(payload["cases"]) != 12:
        raise ValueError(f"Incomplete validated report: {path}")
    if len(payload["matched_task_seed_pairs"]) != 12:
        raise ValueError(f"Paired protocol differs: {path}")
    means, success = {}, {}
    for condition in ("official", "georeuse"):
        aggregate = payload["aggregate"][condition]
        if (aggregate["episodes"], aggregate["all_query_timing"]["queries"],
                aggregate["warmed_query_timing"]["queries"]) != (24, 312, 258):
            raise ValueError(f"Timing/episode protocol differs: {path}")
        means[condition] = float(aggregate["warmed_query_timing"]["mean_ms"])
        success[condition] = aggregate["successes"]
    delta = float(payload["matched_mean_delta_ms"])
    interval = list(map(float, payload["seed_cluster_bootstrap_95pct_ms"]))
    if len(interval) != 2 or interval[0] > interval[1]:
        raise ValueError(f"Invalid descriptive interval: {path}")
    if not all(math.isfinite(value) for value in (*means.values(), delta, *interval)):
        raise ValueError(f"Nonfinite latency summary: {path}")
    return {
        "label": label, "trace_mode": payload.get("profile_trace_mode", "instrumented"),
        "gpu_uuid": payload["gpu_uuid"], "warmed_mean_ms": means,
        "successes": success, "episodes_per_condition": 24,
        "matched_overhead_ms": delta, "descriptive_seed_interval_ms": interval,
        "report": str(path.resolve()),
        "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def plot(payload, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [row for row in payload["rows"] if row["trace_mode"] == "production"]
    figure, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    values = [row["matched_overhead_ms"] for row in rows]
    x = list(range(len(rows)))
    axis.bar(x, values, color="#167c73", width=0.58)
    # Descriptive intervals may not enclose a finite-sample point estimate.
    for index, row in enumerate(rows):
        lower, upper = row["descriptive_seed_interval_ms"]
        axis.vlines(index, lower, upper, color="#333333", linewidth=1.2)
        axis.hlines((lower, upper), index - 0.09, index + 0.09, color="#333333", linewidth=1.2)
        axis.annotate(f"{values[index]:+.2f} ms", (index, max(upper, values[index])),
                      xytext=(0, 7), textcoords="offset points", ha="center", fontsize=10)
    axis.axhline(0, color="#b3443b", linewidth=1)
    axis.set_xticks(x, [row["label"].replace(" / ", "\n") for row in rows], fontsize=9)
    axis.set_ylabel("GeoReuse minus official full-query latency (ms)")
    axis.set_title("Same-GPU Production Profiling: Remaining Overhead", fontsize=13, pad=15)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.set_ylim(min(0, min(row["descriptive_seed_interval_ms"][0] for row in rows)) - 0.3,
                  max(row["descriptive_seed_interval_ms"][1] for row in rows) + 1.5)
    figure.text(0.02, -0.045,
                "Sequential runs, not causal ablations. Three-seed intervals descriptive only. "
                "Positive values mean slower; no speedup yet.", fontsize=8)
    figure.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-stem", type=Path)
    parser.add_argument("--plot-json", type=Path)
    parser.add_argument("--plot-output", type=Path)
    args = parser.parse_args()
    if args.plot_json:
        if not args.plot_output:
            parser.error("--plot-json requires --plot-output")
        plot(json.loads(args.plot_json.read_text()), args.plot_output)
        return
    if not args.output_stem:
        parser.error("--output-stem is required when assembling reports")
    rows = [report_row(path, label) for label, family in REPORTS
            if (path := ROOT / "analysis" / f"{family}_report.json").exists()]
    if not rows or len({row["gpu_uuid"] for row in rows}) != 1:
        raise ValueError("Need completed reports on one physical GPU")
    payload = {
        "rows": rows,
        "limitations": [
            "Sequential profiles are descriptive, not isolated causal ablations.",
            "Instrumented and production trace modes are distinct conditions.",
            "Only three seed blocks; intervals descriptive, not significance claims.",
            "Deterministic timing repeats are not independent quality trials.",
            "Matched episode overhead differs from the difference of query-weighted means.",
            "Positive end-to-end speedup and the full research program remain outstanding.",
        ],
    }
    args.output_stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# Stage 1 Optimization Progress", "", "3 October 2026. Validated completed "
             "same-physical-GPU reports only; no new experiments executed.", "",
             "| Profile | Traces | Official / GeoReuse warmed ms | Matched overhead ms "
             "| Descriptive seed interval ms | Success official / GeoReuse |",
             "|---|---|---:|---:|---:|---:|"]
    plot_path = args.output_stem.with_suffix(".png").resolve()
    if plot_path.exists():
        lines[4:4] = [f"![Production overhead trend]({plot_path})", ""]
    for row in rows:
        old, new = row["warmed_mean_ms"]["official"], row["warmed_mean_ms"]["georeuse"]
        lower, upper = row["descriptive_seed_interval_ms"]
        lines.append(f"| {row['label']} | {row['trace_mode']} | {old:.2f} / {new:.2f} "
                     f"| {row['matched_overhead_ms']:+.2f} | [{lower:.2f}, {upper:.2f}] "
                     f"| {row['successes']['official']}/24 / {row['successes']['georeuse']}/24 |")
    lines += ["", "## Interpretation", ""] + [f"- {item}" for item in payload["limitations"]]
    lines += ["", "GPU availability is checked before each launch/case; those checks "
              "do not guarantee exclusivity throughout a case. CPU component gains must "
              "not be used as causal explanations for larger sequential rollout changes.",
              "", "## Evidence", ""]
    lines += [f"- [{row['label']}]({Path(row['report']).with_suffix('.md')})" for row in rows]
    args.output_stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"completed_profiles": len(rows), "latest": rows[-1]["label"],
                      "latest_matched_overhead_ms": rows[-1]["matched_overhead_ms"]}))


if __name__ == "__main__":
    main()
