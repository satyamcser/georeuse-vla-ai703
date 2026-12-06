#!/usr/bin/env python3
"""Side-by-side head-camera rollout video: no shift | 20 cm shift | 10 deg yaw.

Input: the 6 Dec recording run (VLA-Cache, LIBERO-Spatial task 0, seed 7). Each case saved
one head-camera frame per policy query (frames.npz). The camera change is applied after
query 1, so it first appears at query 2, where the case's geometry trace gives how many of
VLA-Cache's reused head-camera tokens were geometry-unsafe.

Usage: dec7_shift_rollout_video.py <run_root> <out.mp4> <poster.png>
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CASES = [("case-00-shift-0.0", "No shift"), ("case-01-shift-0.20", "20 cm shift"),
         ("case-02-yaw-10", "10° yaw")]
PANEL, PAD, TOP = 336, 12, 54
BG, WHITE, MUTED, ALERT, OK = (16, 40, 59), (255, 255, 255), (170, 190, 205), (240, 170, 40), (16, 160, 110)


def unsafe_at_q2(case: Path):
    for line in (case / "geometry.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("query_index") == 2 and r.get("stream") == "primary" and r.get("status") == "ok":
            g = r["geometry_join_summary"]
            return g["post_attention_candidate_count"] - g["same_token_reuse_count"], g["post_attention_candidate_count"]
    return None


def main() -> int:
    root, out, poster = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    try:
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        bold = small = ImageFont.load_default()
    data = []
    for name, label in CASES:
        c = root / name
        f = np.load(next((c / "videos").glob("primary--*.npz")))["frames"]
        success = "success=True" in next((c / "videos").glob("primary--*.npz")).name
        shift = json.loads((c / "shift.jsonl").read_text().splitlines()[0])
        data.append((label, f, success, shift["first_shifted_query"], unsafe_at_q2(c)))
    n = max(len(d[1]) for d in data)
    width = 3 * PANEL + 4 * PAD
    height = TOP + PANEL + 120
    frames = []
    for q in range(n):
        img = Image.new("RGB", (width, height), BG)
        d = ImageDraw.Draw(img)
        for k, (label, f, success, first, unsafe) in enumerate(data):
            x = PAD + k * (PANEL + PAD)
            idx = min(q, len(f) - 1)
            img.paste(Image.fromarray(f[idx]).resize((PANEL, PANEL), Image.BILINEAR), (x, TOP))
            d.text((x, 14), label, fill=WHITE, font=bold)
            moved = label != "No shift" and q >= first
            if moved:
                d.rectangle([x, TOP, x + PANEL - 1, TOP + PANEL - 1], outline=ALERT, width=4)
                d.text((x + 8, TOP + 8), "camera moved", fill=ALERT, font=small)
            if q >= first and unsafe:
                u, t = unsafe
                d.text((x, TOP + PANEL + 10), f"reused tokens unsafe at query {first}: {u}/{t}",
                       fill=ALERT if u else OK, font=small)
            if q >= len(f) - 1:
                d.text((x, TOP + PANEL + 34), "task succeeded" if success else "task failed",
                       fill=OK if success else ALERT, font=bold)
        d.text((PAD, height - 52), f"Policy query {q} of {n - 1}", fill=WHITE, font=small)
        d.text((PAD, height - 28), "Simulation rollout recorded 6 Dec 2026: VLA-Cache, LIBERO-Spatial task 0, seed 7. "
               "One frame per query; playback illustrative.", fill=MUTED, font=small)
        frames.append(img)
    frames[min(3, n - 1)].save(poster)
    with tempfile.TemporaryDirectory() as tmp:
        k = 0
        for q, fr in enumerate(frames):
            hold = 25 if q in (0, 1, 2) else 10   # linger on the shift moment
            if q == n - 1:
                hold = 30
            for _ in range(hold):
                fr.save(Path(tmp) / f"f{k:05d}.png")
                k += 1
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i",
                        str(Path(tmp) / "f%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
                        str(out)], check=True)
    print(json.dumps([{"case": d[0], "frames": len(d[1]), "success": d[2], "unsafe_q2": d[4]} for d in data]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
