#!/usr/bin/env python3
"""Render a token-grid overlay video of VLA-Cache's reused visual tokens, coloured by geometry.

Input: the historical joint frame/feature capture (LIBERO-Spatial task 0, seed 7, 4 Oct 2026,
VLA-Cache enabled, GeoReuse off, cache-epoch frames). For each saved query it reads the camera
RGB, VLA-Cache's actually reused decoder slots (layer 2, from cache_slots.jsonl), and the
geometry correspondence from the previous query to this one, then colours each reused token:
  green  = same token is geometry-safe (valid correspondence onto itself),
  amber  = content moved to this token from another token (transport would be needed),
  red    = no valid correspondence lands here (recompute needed).
Unreused tokens are left uncoloured. Playback cadence is illustrative, not robot time.

Usage: dec7_reuse_overlay_video.py <capture_dir> <out.mp4>
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GRID, PX = 16, 16
COLORS = {"safe": (16, 160, 110), "transport": (240, 170, 40), "recompute": (220, 60, 50)}


def classify(corr_path: Path, reused_raw: set[int]) -> dict[int, str]:
    if not corr_path.exists():
        return {t: "recompute" for t in reused_raw}
    c = json.loads(corr_path.read_text())
    safe, moved_into = set(), set()
    for s, t, ok in zip(c["source_token_indices"], c["target_token_indices"], c["valid_mask"]):
        if ok:
            (safe if s == t else moved_into).add(t)
    return {t: "safe" if t in safe else "transport" if t in moved_into else "recompute" for t in reused_raw}


def panel(rgb: np.ndarray, labels: dict[int, str], title: str, font) -> Image.Image:
    # Geometry frames are in raw robosuite orientation; rotate 180 degrees for viewing and
    # rotate token ids the same way so the overlay stays aligned.
    img = Image.fromarray(np.ascontiguousarray(rgb[::-1, ::-1])).convert("RGBA").resize((384, 384), Image.NEAREST)
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    s = 384 // GRID
    for t, kind in labels.items():
        r, col = divmod(GRID * GRID - 1 - t, GRID)
        d.rectangle([col * s, r * s, col * s + s - 1, r * s + s - 1], fill=COLORS[kind] + (120,),
                    outline=COLORS[kind] + (255,))
    out = Image.alpha_composite(img, over).convert("RGB")
    canvas = Image.new("RGB", (384, 420), (16, 40, 59))
    canvas.paste(out, (0, 36))
    ImageDraw.Draw(canvas).text((8, 8), title, fill=(255, 255, 255), font=font)
    return canvas


def main() -> int:
    cap, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(x) for x in (cap / "cache_slots.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("kind") == "query"]
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = small = ImageFont.load_default()
    totals = {k: 0 for k in COLORS}
    with tempfile.TemporaryDirectory() as tmp:
        frames = []
        for r in rows:
            q = r["query"]
            arr = np.load(cap / f"frame_coherence_episode_0000_query_{q:04d}.npz")
            layer = r["slots"][2]
            reused = [i for i, s in enumerate(layer)
                      if s.get("computation_query") is not None and s["computation_query"] != q]
            prim = {255 - (p - 1) for p in reused if 1 <= p <= 256}
            wrist = {255 - (p - 257) for p in reused if 257 <= p <= 512}
            lp = classify(cap / f"geometry_correspondence_query_{q:04d}_primary.json", prim)
            lw = classify(cap / f"geometry_correspondence_query_{q:04d}_wrist.json", wrist)
            for lab in (lp, lw):
                for v in lab.values():
                    totals[v] += 1
            a = panel(arr["geometry_primary_rgb"], lp, f"Primary camera  |  query {q}", font)
            b = panel(arr["geometry_wrist_rgb"], lw, f"Wrist camera  |  query {q}", font)
            frame = Image.new("RGB", (800, 500), (16, 40, 59))
            frame.paste(a, (8, 8))
            frame.paste(b, (408, 8))
            d = ImageDraw.Draw(frame)
            x = 12
            for k, name in (("safe", "reused, same token safe"), ("transport", "reused, content moved"),
                            ("recompute", "reused, no valid match")):
                d.rectangle([x, 446, x + 14, 460], fill=COLORS[k])
                d.text((x + 20, 444), name, fill=(255, 255, 255), font=small)
                x += 255
            d.text((12, 472), "Sim replay, LIBERO-Spatial task 0, seed 7 (4 Oct 2026). VLA-Cache layer-2 reuse; "
                   "timing illustrative.", fill=(170, 190, 205), font=small)
            frames.append(frame)
        for i, f in enumerate(frames):
            for rep in range(15):  # 1.5 s per query at 10 fps
                f.save(Path(tmp) / f"f{i * 15 + rep:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i",
                        str(Path(tmp) / "f%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", str(out)], check=True)
    print(json.dumps({"queries": len(rows), "reused_token_labels": totals}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
