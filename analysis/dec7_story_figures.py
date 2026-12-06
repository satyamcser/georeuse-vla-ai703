#!/usr/bin/env python3
"""Story figures for the final Dec 7 deck, from the saved 4 Oct joint frame capture
(LIBERO-Spatial task 0, seed 7; simulation frames).

1. motivation_cameras.png: head and wrist camera views at three queries of one episode.
2. geometry_decision_wrist.png: one wrist query, previous RGB | current RGB | metric depth |
   per-token geometry decision on the current frame (same token / moved here / no valid source).

Usage: dec7_story_figures.py <capture_dir> <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

INK, BG = "#22313F", "#F8FBFF"
SAFE, MOVED, RECOMP = "#10A06E", "#F0AA28", "#DC3C32"


def view(a):
    return np.ascontiguousarray(a[::-1, ::-1])


def load(cap, q):
    return np.load(cap / f"frame_coherence_episode_0000_query_{q:04d}.npz")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})


def motivation(cap: Path, out: Path):
    qs = [0, 4, 8]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4), dpi=200)
    fig.patch.set_facecolor(BG)
    for j, q in enumerate(qs):
        d = load(cap, q)
        for i, (key, name) in enumerate((("geometry_primary_rgb", "Head camera"),
                                         ("geometry_wrist_rgb", "Wrist camera"))):
            ax = axes[i, j]
            ax.imshow(view(d[key]))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{name}, query {q}", fontsize=10, color=INK)
    fig.suptitle("One LIBERO-Spatial episode: the head view barely changes, the wrist view changes every query",
                 fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def decision(cap: Path, out: Path, q: int = 3):
    c = json.loads((cap / f"geometry_correspondence_query_{q:04d}_wrist.json").read_text())
    same, moved = set(), set()
    for s, t, ok in zip(c["source_token_indices"], c["target_token_indices"], c["valid_mask"]):
        if ok:
            (same if s == t else moved).add(t)
    prev, cur = load(cap, q - 1), load(cap, q)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.6), dpi=200)
    axes = axes.ravel()
    fig.patch.set_facecolor(BG)
    axes[0].imshow(view(prev["geometry_wrist_rgb"]))
    axes[0].set_title(f"Cached frame (query {q - 1})")
    axes[1].imshow(view(cur["geometry_wrist_rgb"]))
    axes[1].set_title(f"Current frame (query {q})")
    im = axes[2].imshow(view(cur["geometry_wrist_depth_m"]), cmap="viridis")
    axes[2].set_title("Metric depth (m)")
    cb = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=8)
    axes[3].imshow(view(cur["geometry_wrist_rgb"]), alpha=0.55)
    axes[3].set_title("Geometry decision per token")
    s = 256 // 16
    counts = {"same": 0, "moved": 0, "none": 0}
    for t in range(256):
        r, col = divmod(255 - t, 16)
        if t in same:
            color, k = SAFE, "same"
        elif t in moved:
            color, k = MOVED, "moved"
        else:
            color, k = RECOMP, "none"
        counts[k] += 1
        axes[3].add_patch(Rectangle((col * s, r * s), s, s, facecolor=color, alpha=0.45,
                                    edgecolor="white", linewidth=0.3))
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[3].legend(handles=[Patch(color=SAFE, label=f"reuse in place ({counts['same']})"),
                            Patch(color=MOVED, label=f"transport KV here ({counts['moved']})"),
                            Patch(color=RECOMP, label=f"recompute ({counts['none']})")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return counts


def main() -> int:
    cap, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    style()
    motivation(cap, out / "motivation_cameras.png")
    print(json.dumps(decision(cap, out / "geometry_decision_wrist.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
