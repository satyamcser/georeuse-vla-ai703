#!/usr/bin/env python3
"""Reconcile the natural-motion primary geometry-unsafe share of VLA-Cache's final reuse.

30 Sep 2026 same-frame trace (task 0, seed 7): 39/893 (4.4%) unsafe.
5 Dec 2026 shift-capture no-shift control (tasks 0/1/2/9, seed 7): 0 unsafe.

Both runs use the same tracer join (3 cm depth tolerance, 180-degree patch rotation,
no centre-crop correction). The difference is the temporal frame protocol that feeds
VLA-Cache's pixel static-patch test:
  * 30 Sep: pinned upstream rollout. prev_images is set to the current frame
    (prev_img = replay_images[-1] right after appending the current image), so
    find_static_patches compares the frame with itself and cannot see motion.
  * 5 Dec: cache-epoch protocol. prev_images is the frame the cache was computed from,
    the same frame the geometry join uses as its source.

Usage: dec7_natural_motion_reconcile.py <sep30_trace.jsonl> <dec5_control_geometry.jsonl>
       <dec5_control_summary.json> <out.json>
"""

from __future__ import annotations

import hashlib
import json
import sys


def primary_rows(path: str) -> list[dict]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return [r for r in rows if r.get("stream") == "primary" and r.get("status") == "ok"]


def stats(rows: list[dict]) -> dict:
    invalid = sum(256 - r["correspondence_summary"]["valid_correspondences"] for r in rows)
    cand = sum(r["geometry_join_summary"]["post_attention_candidate_count"] for r in rows)
    unsafe = sum(r["geometry_join_summary"]["recompute_count"]
                 + r["geometry_join_summary"]["transported_token_count"] for r in rows)
    moved = sum(r["correspondence_summary"]["moved_token_count"] for r in rows)
    overlap = [r["selection_summary"]["overlap_count"] for r in rows]
    return {
        "queries": len(rows),
        "post_attention_candidates": cand,
        "unsafe": unsafe,
        "unsafe_share": unsafe / cand,
        "invalid_correspondence_patches": invalid,
        "moved_patches": moved,
        "candidate_share_of_patches": cand / (256 * len(rows)),
        "unsafe_over_invalid_patches": unsafe / invalid if invalid else None,
        "static_attention_overlap_mean": sum(overlap) / len(overlap),
        "orientation_notes": sorted({r.get("patch_orientation_note", "") for r in rows}),
    }


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    sep_path, dec_path, dec_summary_path, out = sys.argv[1:5]
    sep, dec = primary_rows(sep_path), primary_rows(dec_path)
    dec_cfg = json.load(open(dec_summary_path))
    first_query_match = {
        "sep30_q1_valid": sep[0]["correspondence_summary"]["valid_correspondences"],
        "dec5_task0_q1_valid": dec[0]["correspondence_summary"]["valid_correspondences"],
        "sep30_q1_overlap": sep[0]["selection_summary"]["overlap_count"],
        "dec5_task0_q1_overlap": dec[0]["selection_summary"]["overlap_count"],
        "sep30_q1_candidates": sep[0]["geometry_join_summary"]["post_attention_candidate_count"],
        "dec5_task0_q1_candidates": dec[0]["geometry_join_summary"]["post_attention_candidate_count"],
    }
    result = {
        "label": "Natural-motion primary unsafe share: 4.4% (30 Sep) vs 0% (5 Dec control)",
        "inputs": {p: sha(p) for p in (sep_path, dec_path, dec_summary_path)},
        "sep30_trace": stats(sep),
        "dec5_control": stats(dec),
        "dec5_temporal_frame_protocol": dec_cfg.get("config", dec_cfg).get(
            "temporal_frame_protocol", dec_cfg.get("temporal_frame_protocol")),
        "sep30_temporal_frame_protocol": "pinned upstream (option did not exist; config has no field)",
        "first_query_same_frame_check": first_query_match,
    }
    json.dump(result, open(out, "w"), indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
