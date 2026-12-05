"""Plot geometry opportunity counts, explicitly not validated neural reuse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = list(report["streams"])
    keys = (
        ("restricted_eligible_targets", "Existing restricted pool", "#228b73"),
        ("source_attention_excluded_eligible_targets", "Exclude attention origins", "#336abd"),
        ("all_source_eligible_targets", "All-source diagnostic", "#a95063"),
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    x = np.arange(len(labels))
    for index, (key, label, color) in enumerate(keys):
        values = [report["streams"][stream]["means"][key] for stream in labels]
        bars = ax.bar(x + (index - 1) * 0.23, values, width=0.22, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
    ax.set_xticks(x, [stream.title() for stream in labels])
    ax.set_ylim(0, 180)
    ax.set_ylabel("Mean unique geometry-eligible targets / cached query")
    ax.set_title("Beyond the static candidate pool", loc="left", weight="bold", pad=22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.16)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(0.12, 0.13, "Corrected cache-epoch | LIBERO task 0, seed 7 | 9 cached queries/camera",
             fontsize=10)
    fig.text(
        0.12, 0.09, "Geometry only: collision and recorded attention exclusions applied.",
        fontsize=9, color="#444444",
    )
    fig.text(
        0.12, 0.05, "KV freshness, coherence and neural safety unmeasured. Not a speedup.",
        fontsize=9, color="#444444",
    )
    fig.subplots_adjust(bottom=0.23, top=0.87, left=0.12, right=0.97)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
