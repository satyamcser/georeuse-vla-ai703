#!/usr/bin/env python3
"""Render a demo video of geometry correspondence on the moving wrist camera.

Input: the historical joint frame/feature capture (LIBERO-Spatial task 0, seed 7, 4 Oct 2026).
For each saved query q >= 1 it shows the previous and the current wrist image side by side
and draws, for each token with a valid depth-and-pose correspondence, a line from its
position in the previous frame to its position in the current frame:
  grey dot   = token stays on the same position (reuse in place),
  teal line  = drawn on the current frame from the token's old position to its new one,
  red square = no valid correspondence (recompute).
Playback cadence is illustrative, not robot time.

Usage: dec7_wrist_correspondence_video.py <capture_dir> <out.mp4>
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GRID, S = 16, 384 // 16


def view(rgb):
    return Image.fromarray(np.ascontiguousarray(rgb[::-1, ::-1])).resize((384, 384), Image.BILINEAR)


def centre(tok):
    r, c = divmod(GRID * GRID - 1 - tok, GRID)  # 180-degree view rotation
    return c * S + S // 2, r * S + S // 2


def main() -> int:
    cap, out = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = small = ImageFont.load_default()
    frames, stats = [], []
    for q in range(1, 10):
        cj = cap / f"geometry_correspondence_query_{q:04d}_wrist.json"
        if not cj.exists():
            continue
        c = json.loads(cj.read_text())
        prev = np.load(cap / f"frame_coherence_episode_0000_query_{q - 1:04d}.npz")["geometry_wrist_rgb"]
        cur = np.load(cap / f"frame_coherence_episode_0000_query_{q:04d}.npz")["geometry_wrist_rgb"]
        frame = Image.new("RGB", (800, 500), (16, 40, 59))
        frame.paste(view(prev), (8, 44))
        frame.paste(view(cur), (408, 44))
        d = ImageDraw.Draw(frame)
        d.text((12, 12), f"Wrist camera, query {q - 1} (cached)", fill=(255, 255, 255), font=font)
        d.text((412, 12), f"Wrist camera, query {q} (current)", fill=(255, 255, 255), font=font)
        same = moved = invalid = 0
        for s_tok, t_tok, ok in zip(c["source_token_indices"], c["target_token_indices"], c["valid_mask"]):
            sx, sy = centre(s_tok)
            if not ok:
                invalid += 1
                d.rectangle([8 + sx - 4, 44 + sy - 4, 8 + sx + 4, 44 + sy + 4], outline=(220, 60, 50), width=2)
                continue
            tx, ty = centre(t_tok)
            if s_tok == t_tok:
                same += 1
                d.ellipse([408 + tx - 2, 44 + ty - 2, 408 + tx + 2, 44 + ty + 2], fill=(200, 200, 200))
            else:
                moved += 1
                d.line([408 + sx, 44 + sy, 408 + tx, 44 + ty], fill=(20, 200, 170), width=2)
                d.ellipse([408 + tx - 2, 44 + ty - 2, 408 + tx + 2, 44 + ty + 2], fill=(20, 200, 170))
        stats.append({"query": q, "same": same, "moved": moved, "invalid": invalid})
        d.text((12, 440), f"same position {same}   moved to another token {moved}   no valid match {invalid}",
               fill=(255, 255, 255), font=small)
        d.text((12, 468), "Sim replay, task 0, seed 7 (4 Oct 2026). Lines: where each surface moved; dots mark the new token.", fill=(170, 190, 205), font=small)
        frames.append(frame)
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            for rep in range(15):
                f.save(Path(tmp) / f"f{i * 15 + rep:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i",
                        str(Path(tmp) / "f%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", str(out)], check=True)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
