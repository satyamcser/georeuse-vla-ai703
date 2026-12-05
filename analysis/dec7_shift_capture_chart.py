#!/usr/bin/env python3
"""Chart for the Dec 7 deck: measured geometry-unsafe share of VLA-Cache's final reuse
at the first shifted query, plus task success, from the shift-capture result.json.

Usage: dec7_shift_capture_chart.py <result.json> <out.png>
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEAL = "#0B7A6D"
SLATE = "#3F6587"
INK = "#22313F"
GRID = "#D8E0E8"
BG = "#F8FBFF"


def main() -> int:
    result = json.load(open(sys.argv[1]))
    cases = {c["case"]: c for c in result["cases"]}

    def join(name: str, cam: str) -> tuple[int, int]:
        j = cases[name]["first_shifted_query_join"][cam]
        return j["unsafe"], j["candidates"]

    def succ(names: list[str]) -> str:
        return " · ".join(f"{cases[n]['successes']}/{cases[n]['episodes']}" for n in names)

    groups = [
        ("No shift (control)", "case-00-official-shift-0.0", ["case-00-official-shift-0.0"], "VLA-Cache"),
        ("3 cm shift", "case-02-official-shift-0.03",
         ["case-01-full-shift-0.03", "case-02-official-shift-0.03", "case-03-georeuse-shift-0.03"],
         "all three arms"),
        ("5 cm shift", "case-05-official-shift-0.05",
         ["case-04-full-shift-0.05", "case-05-official-shift-0.05", "case-06-georeuse-shift-0.05"],
         "all three arms"),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(9.84, 3.63), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    width = 0.34
    for i, (label, case, succ_cases, arms) in enumerate(groups):
        for off, cam, color in ((-width / 2, "primary", TEAL), (width / 2, "wrist", SLATE)):
            u, n = join(case, cam)
            pct = 100.0 * u / n
            ax.bar(i + off, pct, width, color=color, label=None)
            ax.text(i + off, pct + 2, f"{pct:.1f}%\n{u}/{n}", ha="center", va="bottom",
                    fontsize=8, fontweight="bold")
        ax.text(i, -17, f"{label}", ha="center", va="top", fontsize=9, fontweight="bold")
        detail = (f"Success {succ(succ_cases)} (VLA-Cache)" if len(succ_cases) == 1 else
                  f"Success {succ(succ_cases)}\n(full · VLA-Cache · GeoReuse)")
        ax.text(i, -25, detail, ha="center", va="top", fontsize=8)
    ax.set_xticks([])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Final reused tokens\ngeometry-unsafe (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9AA8B5")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=TEAL, label="Primary (agentview) camera"),
                       Patch(color=SLATE, label="Wrist camera")],
              loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False, fontsize=8, ncol=2)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.25)
    fig.savefig(sys.argv[2], facecolor=BG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
