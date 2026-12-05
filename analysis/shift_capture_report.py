"""Summarize the kill-test shift capture: VLA-Cache final reuse vs geometry under camera shift.

For each case directory (case-NN-<arm>-shift-<m>):
- episode success from the evaluator log;
- for the first shifted query of every episode (from shift.jsonl), VLA-Cache's final
  post-attention reused tokens joined with same-frame geometry, per stream:
  candidates, same-token safe, transported, recompute -> unsafe share.
Also reports the same join for unshifted queries (natural motion) as a baseline.
Engineering run, not certification.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CASE_RE = re.compile(r"case-(\d+)-(full|official|georeuse)-shift-([0-9.]+)$")


def split_episodes(records):
    episodes, current, last = [], [], None
    for r in records:
        q = r["query_index"]
        if last is not None and q < last:
            episodes.append(current)
            current = []
        current.append(r)
        last = q
    if current:
        episodes.append(current)
    return episodes


def add(t, s):
    t["calls"] += 1
    t["candidates"] += s["post_attention_candidate_count"]
    t["same_token_safe"] += s["same_token_reuse_count"]
    t["transported"] += s["transported_token_count"]
    t["recompute"] += s["recompute_count"]


def finish(t):
    t["unsafe"] = t["candidates"] - t["same_token_safe"]
    t["unsafe_share"] = t["unsafe"] / t["candidates"] if t["candidates"] else None
    return t


def blank():
    return {"calls": 0, "candidates": 0, "same_token_safe": 0, "transported": 0, "recompute": 0}


def case_summary(d: Path):
    m = CASE_RE.match(d.name)
    log = next(p for p in (d / "logs").glob("EVAL-*.txt") if not p.name.endswith("summary.json"))
    successes = [l.strip() == "Success: True" for l in log.read_text().splitlines()
                 if l.startswith("Success:")]
    shifts = [json.loads(l) for l in (d / "shift.jsonl").read_text().splitlines() if l.strip()]
    first_shifted = {s["env_index"]: s["first_shifted_query"] for s in shifts}
    geo = d / "geometry.jsonl"
    records = [json.loads(l) for l in geo.read_text().splitlines() if l.strip()] if geo.exists() else []
    records = [r for r in records if r.get("status") == "ok"]
    at_shift = {"primary": blank(), "wrist": blank()}
    other = {"primary": blank(), "wrist": blank()}
    for env_index, episode in enumerate(split_episodes(records)):
        fq = first_shifted.get(env_index)
        for r in episode:
            target = at_shift if r["query_index"] == fq else other
            add(target[r["stream"]], r["geometry_join_summary"])
    return {
        "case": d.name, "arm": m[2], "shift_m": float(m[3]),
        "exit_code": int((d / "exit_code.txt").read_text()),
        "episodes": len(successes), "successes": sum(successes), "episode_success": successes,
        "shift_events": len(shifts),
        "first_shifted_query_join": {k: finish(v) for k, v in at_shift.items()},
        "other_query_join": {k: finish(v) for k, v in other.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    cases = [case_summary(d) for d in sorted(args.run_root.iterdir())
             if CASE_RE.match(d.name) and (d / "exit_code.txt").exists()]
    payload = {"label": "Kill-test shift capture, engineering run, not certification",
               "run_root": str(args.run_root), "cases": cases}
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["| Case | Success | Primary unsafe at first shifted query | Wrist unsafe at first shifted query | Primary unsafe, other queries |",
             "|---|---:|---:|---:|---:|"]
    for c in cases:
        def fmt(t):
            return "-" if not t["candidates"] else f"{t['unsafe']}/{t['candidates']} ({100*t['unsafe_share']:.1f}%)"
        lines.append(f"| {c['case']} | {c['successes']}/{c['episodes']} | "
                     f"{fmt(c['first_shifted_query_join']['primary'])} | "
                     f"{fmt(c['first_shifted_query_join']['wrist'])} | "
                     f"{fmt(c['other_query_join']['primary'])} |")
    args.output_json.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
