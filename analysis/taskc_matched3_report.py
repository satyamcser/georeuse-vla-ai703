"""Summarize the Task C 3-arm engineering run (full inference / official VLA-Cache / GeoReuse).

Input: a mirrored run root (artifacts/remote/<run>). Output: JSON + Markdown.
Label: engineering run under host load, not certification.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean, median

ARMS = ("full", "official", "georeuse")
CASE_RE = re.compile(r"case-(\d+)-r(\d+)-(full|official|georeuse)-seed-(\d+)$")


def pct(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def ts(text):
    return datetime.strptime(text.strip(), "%Y-%m-%dT%H:%M:%SZ")


def load_case(path: Path):
    m = CASE_RE.match(path.name)
    rows = [json.loads(l) for l in (path / "query_timing.jsonl").read_text().splitlines() if l.strip()]
    warmed = [r["elapsed_ms"] for r in rows if not r["excluded_warmup"]]
    log = next((path / "logs").glob("EVAL-*[0-9].txt"), None) or next(
        p for p in (path / "logs").glob("EVAL-*.txt"))
    successes = [line.strip() == "Success: True"
                 for line in log.read_text().splitlines() if line.startswith("Success:")]
    memory = json.loads((path / "query_timing.memory.json").read_text())
    return {
        "case": path.name, "index": int(m[1]), "repeat": int(m[2]), "arm": m[3], "seed": int(m[4]),
        "queries": len(rows), "warmed_queries": len(warmed), "warmed_ms": warmed,
        "warmed_mean_ms": mean(warmed) if warmed else None,
        "episode_success": successes,
        "exit_code": int((path / "exit_code.txt").read_text()),
        "started_at": (path / "started_at.txt").read_text().strip(),
        "ended_at": (path / "ended_at.txt").read_text().strip(),
        "cpu_load_before": (path / "cpu_load_before.txt").read_text().split()[:3],
        "peak_allocated_gib": memory.get("peak_allocated_bytes", 0) / 2**30,
        "peak_reserved_gib": memory.get("peak_reserved_bytes", 0) / 2**30,
    }


def load_samples(root: Path):
    out = []
    for line in (root / "host_samples.tsv").read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        try:
            when = ts(parts[0])
            load1 = float(parts[1].split()[0])
            free, util = (int(x.strip()) for x in parts[2].split(","))
        except ValueError:
            continue
        out.append((when, load1, free, util))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    root = args.run_root
    cases = sorted((load_case(p) for p in root.iterdir() if CASE_RE.match(p.name)
                    and (p / "exit_code.txt").exists()), key=lambda c: c["index"])
    samples = load_samples(root)
    cores = int((root / "cpu_cores.txt").read_text())
    for c in cases:
        window = [s for s in samples if ts(c["started_at"]) <= s[0] <= ts(c["ended_at"])]
        c["load1_during"] = {"n": len(window),
                             "mean": mean(s[1] for s in window) if window else None,
                             "max": max(s[1] for s in window) if window else None}
    arms = {}
    for arm in ARMS:
        cs = [c for c in cases if c["arm"] == arm and c["exit_code"] == 0]
        pooled = [v for c in cs for v in c["warmed_ms"]]
        eps = [s for c in cs for s in c["episode_success"]]
        arms[arm] = {
            "cases": len(cs), "episodes": len(eps), "successes": sum(eps),
            "warmed_queries": len(pooled),
            "mean_ms": mean(pooled) if pooled else None,
            "p50_ms": pct(pooled, 0.5), "p95_ms": pct(pooled, 0.95),
            "mean_of_case_means_ms": mean(c["warmed_mean_ms"] for c in cs) if cs else None,
            "peak_allocated_gib_max": max((c["peak_allocated_gib"] for c in cs), default=None),
        }
    blocks = {}
    for c in cases:
        if c["exit_code"] == 0:
            blocks.setdefault((c["repeat"], c["seed"]), {})[c["arm"]] = c["warmed_mean_ms"]
    paired = {}
    for a, b in (("georeuse", "official"), ("official", "full"), ("georeuse", "full")):
        deltas = [v[a] - v[b] for v in blocks.values() if a in v and b in v]
        paired[f"{a}_minus_{b}"] = {
            "blocks": len(deltas), "deltas_ms": deltas,
            "mean_ms": mean(deltas) if deltas else None,
            "median_ms": median(deltas) if deltas else None,
            "min_ms": min(deltas) if deltas else None, "max_ms": max(deltas) if deltas else None,
            "blocks_negative": sum(d < 0 for d in deltas),
        }
    payload = {
        "label": "Engineering run under host load, not certification",
        "run_root": str(root),
        "waiver": (root / "waiver.txt").read_text(),
        "cpu_cores": cores,
        "host_load1": {"samples": len(samples),
                       "mean": mean(s[1] for s in samples) if samples else None,
                       "max": max(s[1] for s in samples) if samples else None},
        "arms": arms, "paired_block_deltas": paired,
        "cases": [{k: v for k, v in c.items() if k != "warmed_ms"} for c in cases],
        "warmup_rule": "Exclude first 3 process queries and first 2 queries of each task.",
        "not_recorded": "Per-query reuse/move counts: production trace mode (trace detail none) "
                        "was used to keep timing comparable with the 3 Oct profile.",
    }
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# Task C 3-arm engineering run", "",
             f"**{payload['label']}.** Host load (1-min) mean "
             f"{payload['host_load1']['mean']:.1f}, max {payload['host_load1']['max']:.1f} on {cores} cores.", "",
             "| Arm | Episodes OK | Warmed queries | Mean ms | p50 ms | p95 ms |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        a = arms[arm]
        if a["mean_ms"] is None:
            lines.append(f"| {arm} | {a['successes']}/{a['episodes']} | 0 | - | - | - |")
        else:
            lines.append(f"| {arm} | {a['successes']}/{a['episodes']} | {a['warmed_queries']} | "
                         f"{a['mean_ms']:.2f} | {a['p50_ms']:.2f} | {a['p95_ms']:.2f} |")
    lines += ["", "| Paired (seed x repeat blocks) | Blocks | Mean ms | Median ms | Min | Max | Blocks < 0 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in paired.items():
        if v["blocks"]:
            lines.append(f"| {k} | {v['blocks']} | {v['mean_ms']:+.2f} | {v['median_ms']:+.2f} | "
                         f"{v['min_ms']:+.2f} | {v['max_ms']:+.2f} | {v['blocks_negative']} |")
    args.output_json.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
