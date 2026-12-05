"""Audit what the Stage 0 camera-shift probe saved and recompute what the saved data allows.

Question: under the 3 and 5 cm agentview shift, what share of VLA-Cache's FINAL
reused tokens (after its task-attention filter) are geometry-unsafe at the
same token position? This script never estimates missing data. It
(1) inventories the probe files, (2) recomputes the pre-attention numbers the
probe did save, (3) recomputes the existing hybrid stress projection (real
post-attention ids from a separate unshifted rollout x probe geometry) under
both patch-orientation conventions, and (4) reports the same-frame
natural-motion evidence, which is real post-attention data but has no
controlled 3/5 cm shift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from analysis.stage1_post_attention_geometry_join_projection import load_correspondence
from georeuse.experiments.vla_cache_geometry_join import join_post_attention_tokens_with_geometry
from georeuse.experiments.vla_cache_rollout_geometry import _vla_patch_ids_to_raw_token_ids

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / (
    "artifacts/remote/libero-vla-cache-static-patch-probe/"
    "libero-spatial-task0-agentview-vla-cache-static-probe-20260929"
)
ATTENTION_TRACE = ROOT / (
    "artifacts/remote/stage1-vla-cache-attention-trace/"
    "with-cache-tasks-0-trials-1-seed-7-20260929Tstage1/vla_cache_selection_trace.jsonl"
)
SAME_FRAME_TRACE = ROOT / (
    "artifacts/remote/stage1-same-frame-geometry-trace/"
    "with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe/"
    "vla_cache_same_frame_geometry_trace.jsonl"
)
SHIFTS = (0.0, 0.01, 0.03, 0.05)
ATTENTION_FIELDS = ("attention", "attn", "score", "top_attention", "task_relevant", "remaining")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory() -> dict:
    files = sorted(p for p in PROBE.rglob("*") if p.is_file())
    config = json.loads((PROBE / "config.json").read_text())
    rows = json.loads((PROBE / "artifacts/rows.json").read_text())

    def walk_keys(value, prefix=""):
        if isinstance(value, dict):
            for key, inner in value.items():
                yield prefix + key
                yield from walk_keys(inner, prefix + key + ".")

    row_keys = sorted(set(k for row in rows for k in walk_keys(row)))
    attention_like = [k for k in row_keys if any(f in k.lower() for f in ATTENTION_FIELDS)]
    return {
        "probe_root": str(PROBE.relative_to(ROOT)),
        "files": [{"path": str(p.relative_to(PROBE)), "bytes": p.stat().st_size,
                   "sha256": sha256(p)} for p in files],
        "config": config,
        "runner": json.loads((PROBE / "manifest.json").read_text())["metadata"],
        "row_fields": row_keys,
        "attention_like_fields_in_rows": attention_like,
        "npy_arrays_saved": [p.name for p in files if p.suffix == ".npy"],
        "georeuse_plan_in_rows": any("georeuse_plan" in row for row in rows),
        "facts": [
            "Runner calls only experiments.robot.vla_cache_utils.find_static_patches on "
            "prepared source/target images; no OpenVLA-OFT model is loaded, so no "
            "attention scores or task_relevant_selection output exist for shifted frames.",
            "config.top_k=150 is find_static_patches' patch budget, not the attention top-k.",
            "No RGB/depth arrays were saved (save_arrays was off), so the shifted frames "
            "cannot be re-fed to the model offline.",
            "Source and target are the same simulator state (init state 0 after 3 no-op "
            "steps); the target camera is translated along world x only.",
        ],
    }


def pre_attention_recompute() -> list[dict]:
    rows = json.loads((PROBE / "artifacts/rows.json").read_text())
    out = []
    for index, row in enumerate(rows):
        corr = load_correspondence(PROBE / f"artifacts/correspondence_shift_{index}.json")
        selected = np.asarray(row["official_static_patch_ids"], dtype=np.int64)
        valid = corr.valid_mask[selected]
        same = valid & (corr.target_token_indices[selected] == corr.source_token_indices[selected])
        moved = valid & ~same
        invalid = ~valid
        saved = row["static_summary"]
        recomputed = {
            "selected": int(selected.size), "same_token_safe": int(same.sum()),
            "moved": int(moved.sum()), "invalid": int(invalid.sum()),
        }
        matches = (
            recomputed["selected"] == saved["selected_static_count"]
            and recomputed["same_token_safe"] == saved["selected_same_token_valid_count"]
            and recomputed["moved"] == saved["selected_moved_token_count"]
            and recomputed["invalid"] == saved["selected_invalid_count"]
        )
        out.append({
            "camera_shift_x_m": row["camera_shift_m"][0],
            "stage": "find_static_patches output, BEFORE task-attention filter",
            **recomputed,
            "unsafe": recomputed["moved"] + recomputed["invalid"],
            "unsafe_share": (recomputed["moved"] + recomputed["invalid"]) / selected.size,
            "matches_saved_summary": matches,
        })
    return out


def hybrid_projection() -> dict:
    records = [json.loads(line) for line in ATTENTION_TRACE.read_text().splitlines() if line.strip()]
    primary = [r["summary"] for r in records if r["summary"]["stream"] == "primary"]
    variants = {}
    for orientation in ("as_published_no_rotation", "rotated_180_to_raw_camera"):
        rows = []
        for index, shift in enumerate(SHIFTS):
            corr = load_correspondence(PROBE / f"artifacts/correspondence_shift_{index}.json")
            totals = {"calls": 0, "post_attention_candidates": 0, "same_token_safe": 0,
                      "transported": 0, "recompute": 0}
            for summary in primary:
                offset = int(summary["token_offset"])
                if orientation == "as_published_no_rotation":
                    token_ids = summary["remaining_token_ids"]
                else:
                    token_ids = _vla_patch_ids_to_raw_token_ids(
                        summary["remaining_patch_ids"], token_offset=offset, rows=16, cols=16
                    )
                join = join_post_attention_tokens_with_geometry(
                    stream="primary", remaining_token_ids=token_ids,
                    token_offset=offset, correspondence=corr,
                )
                s = asdict(join.summary)
                totals["calls"] += 1
                totals["post_attention_candidates"] += s["post_attention_candidate_count"]
                totals["same_token_safe"] += s["same_token_reuse_count"]
                totals["transported"] += s["transported_token_count"]
                totals["recompute"] += s["recompute_count"]
            unsafe = totals["post_attention_candidates"] - totals["same_token_safe"]
            rows.append({"camera_shift_x_m": shift, **totals, "unsafe": unsafe,
                         "unsafe_share": unsafe / totals["post_attention_candidates"]})
        variants[orientation] = rows
    return {
        "label": "HYBRID STRESS PROJECTION, not a measurement of VLA-Cache under shift",
        "why_not_the_answer": [
            "Post-attention ids come from an UNSHIFTED rollout (task 0, seed 7, 9 primary "
            "calls), not from VLA-Cache run on the shifted frames; under a real shift the "
            "static selection and the attention filter would both change.",
            "Rollout frames and probe frames are different simulator states.",
            "VLA patch ids are in the 180-degree-rotated, 0.9-area center-cropped model "
            "frame; probe correspondence is on the raw 128x128 camera token grid. The "
            "published Sep 29 projection joined ids without rotation; both variants are "
            "shown. Neither corrects the crop gap (~5 px mean at 256 px, per "
            "analysis/stage1_model_pixel_registration_20261003.md).",
        ],
        "attention_trace_sha256": sha256(ATTENTION_TRACE),
        "variants": variants,
    }


def same_frame_natural_motion() -> dict:
    records = [json.loads(l) for l in SAME_FRAME_TRACE.read_text().splitlines() if l.strip()]
    out = {}
    for stream in ("primary", "wrist"):
        totals = {"calls": 0, "post_attention_candidates": 0, "same_token_safe": 0,
                  "transported": 0, "recompute": 0}
        for record in records:
            if record["stream"] != stream or record["status"] != "ok":
                continue
            s = record["geometry_join_summary"]
            totals["calls"] += 1
            totals["post_attention_candidates"] += s["post_attention_candidate_count"]
            totals["same_token_safe"] += s["same_token_reuse_count"]
            totals["transported"] += s["transported_token_count"]
            totals["recompute"] += s["recompute_count"]
        unsafe = totals["post_attention_candidates"] - totals["same_token_safe"]
        out[stream] = {**totals, "unsafe": unsafe,
                       "unsafe_share": unsafe / totals["post_attention_candidates"]}
    return {
        "label": "REAL post-attention final reuse set, same-frame geometry, natural rollout "
                 "motion only (no controlled 3/5 cm shift)",
        "run": "LIBERO-Spatial task 0, seed 7, 1 episode, 10 cached queries",
        "trace_sha256": sha256(SAME_FRAME_TRACE),
        "streams": out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(ROOT / "runs"):
        parser.error("Output must be under project runs")
    payload = {
        "question": "Share of VLA-Cache FINAL (post-attention) reused tokens that are "
                    "geometry-unsafe under 3 and 5 cm camera shift",
        "answer_status": "NOT COMPUTABLE FROM SAVED DATA",
        "script_sha256": sha256(Path(__file__)),
        "inventory": inventory(),
        "pre_attention_recompute": pre_attention_recompute(),
        "hybrid_projection": hybrid_projection(),
        "same_frame_natural_motion": same_frame_natural_motion(),
        "capture_needed": [
            "Re-run the agentview shift probe with the OpenVLA-OFT checkpoint loaded and "
            "official VLA-Cache enabled: query 0 on the unshifted frame (fills the cache), "
            "query 1 on the 3 cm and 5 cm shifted frame of the SAME simulator state.",
            "At query 1 log task_relevant_selection inputs and outputs: static patch ids, "
            "the attention scores/top-attention ids at the selection layer, and the final "
            "remaining (reused) patch ids per stream, plus token_offset.",
            "Save source/target RGB, metric depth, intrinsics and camera pose (save_arrays) "
            "so geometry and the VLA-Cache selector can be replayed on CPU.",
            "Apply the same 180-degree rotation and 0.9-area center-crop registration the "
            "Stage 1 tracer uses when joining model patch ids to camera-token geometry.",
            "Cover more than init state 0 of task 0 (e.g. tasks 0/1/2/9 x a few init "
            "states) to get a denominator larger than one scene.",
        ],
    }
    with output.open("x") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(json.dumps({k: payload[k] for k in ("pre_attention_recompute", "same_frame_natural_motion")}, indent=1))
    print(json.dumps(payload["hybrid_projection"]["variants"], indent=1))
    print("attention-like row fields:", payload["inventory"]["attention_like_fields_in_rows"])
    print("npy saved:", payload["inventory"]["npy_arrays_saved"])


if __name__ == "__main__":
    main()
