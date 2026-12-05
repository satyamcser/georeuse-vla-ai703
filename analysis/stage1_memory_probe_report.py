#!/usr/bin/env python3
"""Validate and summarize the short RTX 3090 memory-fit probe."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.stage1_correspondence_optimized_profile_report import (  # noqa: E402
    load_jsonl,
    parse_stdout,
)
from analysis.stage1_paired_profile_report import (  # noqa: E402
    TASKS,
    timing_stats,
    validate_queries,
)

BYTES_PER_GIB = 1024 ** 3
EXPECTED_CASES = (
    ("case-00-official-seed-7", "official"),
    ("case-01-georeuse-seed-7", "georeuse"),
)


def bytes_to_gib(value: int | float) -> float:
    return float(value) / BYTES_PER_GIB


def load_csv_selected_gpu(case_dir: Path, gpu_index: str) -> str:
    with (case_dir / "gpu_before.csv").open() as handle:
        rows = list(csv.reader(handle, skipinitialspace=True))
    selected = [row for row in rows if row and row[0] == gpu_index]
    if len(selected) != 1:
        raise ValueError("Selected GPU missing from occupancy snapshot")
    return selected[0][1]


def build_payload(root: Path) -> dict:
    if (root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("Memory-fit probe is incomplete or did not exit successfully")
    if (root / "memory_fit_probe.txt").read_text().strip().lower() != "true":
        raise ValueError("Run root is not marked as a memory-fit probe")
    gpu_index = (root / "gpu.txt").read_text().strip()
    minimum_free_mib = int((root / "minimum_free_mib.txt").read_text().strip())
    found = {path.name for path in root.glob("case-*") if path.is_dir()}
    if found != {name for name, _ in EXPECTED_CASES}:
        raise ValueError("Expected exactly the two planned probe case directories")

    source_hashes, gpu_uuids = set(), set()
    cases = []
    for case_name, label in EXPECTED_CASES:
        case_dir = root / case_name
        manifest = json.loads((case_dir / "query_timing.manifest.json").read_text())
        if (manifest["label"], manifest["seed"], manifest["tasks"]) != (label, 7, list(TASKS)):
            raise ValueError("Case manifest does not match the planned probe")
        expected_mode = "off" if label == "official" else (
            "kv-transport-inline-filter-dynamic-wrist-risk"
        )
        if manifest["cuda_visible_devices"] != gpu_index or manifest["mode"] != expected_mode:
            raise ValueError("Probe case uses an unexpected GPU or cache mode")
        source_hashes.add(manifest["transport_source_sha256"])
        gpu_uuids.add(load_csv_selected_gpu(case_dir, gpu_index))
        queries = load_jsonl(case_dir / "query_timing.jsonl")
        validate_queries(queries)
        episodes = parse_stdout(case_dir)
        if len(episodes) != len(TASKS) or {row["seed"] for row in episodes} != {7}:
            raise ValueError("Probe stdout does not contain the expected four episodes")
        memory = json.loads((case_dir / "query_timing.memory.json").read_text())
        if memory.get("completed") is not True:
            raise ValueError("Probe case memory summary says the run did not complete")
        required_memory = {
            "peak_allocated_bytes", "peak_reserved_bytes", "free_bytes_at_end",
            "total_bytes", "runner_elapsed_seconds",
        }
        if not required_memory <= set(memory):
            raise ValueError("Probe memory summary is missing required fields")
        cases.append({
            "case": case_name,
            "label": label,
            "successes": sum(row["success"] for row in episodes),
            "episodes": len(episodes),
            "reported_mean_step_ms": mean(row["average_step_ms"] for row in episodes),
            "all_query_timing": timing_stats(queries),
            "warmed_query_timing": timing_stats(
                [row for row in queries if not row["excluded_warmup"]]
            ),
            "runner_elapsed_seconds": float(memory["runner_elapsed_seconds"]),
            "peak_allocated_gib": bytes_to_gib(memory["peak_allocated_bytes"]),
            "peak_reserved_gib": bytes_to_gib(memory["peak_reserved_bytes"]),
            "free_at_end_gib": bytes_to_gib(memory["free_bytes_at_end"]),
            "total_gib": bytes_to_gib(memory["total_bytes"]),
            "memory_scope": memory.get("scope", ""),
        })
    if len(source_hashes) != 1 or len(gpu_uuids) != 1:
        raise ValueError("Transport implementation or physical GPU changed during the probe")
    total_runtime_seconds = sum(row["runner_elapsed_seconds"] for row in cases)
    projected_full_runtime_minutes = total_runtime_seconds * 6 / 60
    return {
        "root": str(root),
        "complete": True,
        "host": (root / "host.txt").read_text().strip(),
        "physical_gpu": gpu_index,
        "gpu_uuid": next(iter(gpu_uuids)),
        "minimum_free_mib": minimum_free_mib,
        "transport_source_sha256": next(iter(source_hashes)),
        "cases": cases,
        "total_probe_runtime_seconds": total_runtime_seconds,
        "projected_full_runtime_minutes": projected_full_runtime_minutes,
        "max_peak_reserved_gib": max(row["peak_reserved_gib"] for row in cases),
        "min_free_at_end_gib": min(row["free_at_end_gib"] for row in cases),
        "median_warmed_query_ms": {
            row["label"]: row["warmed_query_timing"]["median_ms"] for row in cases
        },
        "limitations": [
            "This two-case probe checks runtime and allocator-memory fit only; it is not a "
            "full latency or quality comparison.",
            "PyTorch allocator peaks exclude non-PyTorch allocations such as simulator or "
            "driver allocations.",
            "Full-batch runtime projection assumes the same host/device conditions remain "
            "available and uncontended.",
        ],
    }


def render_markdown(payload: dict) -> str:
    lines = [
        "# RTX 3090 Memory-Fit Probe",
        "",
        f"Host `{payload['host']}`; GPU `{payload['physical_gpu']}`; "
        f"UUID `{payload['gpu_uuid']}`.",
        "",
        "| Case | Success | Runtime min | Peak reserved GiB | Free at end GiB | Warmed median ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["cases"]:
        lines.append(
            f"| {row['label']} | {row['successes']}/{row['episodes']} | "
            f"{row['runner_elapsed_seconds'] / 60:.2f} | {row['peak_reserved_gib']:.2f} | "
            f"{row['free_at_end_gib']:.2f} | {row['warmed_query_timing']['median_ms']:.2f} |"
        )
    lines.extend([
        "",
        f"Total probe runtime: `{payload['total_probe_runtime_seconds'] / 60:.2f}` minutes.",
        f"Projected 12-case full-batch runtime at the same pace: "
        f"`{payload['projected_full_runtime_minutes']:.2f}` minutes.",
        f"Maximum PyTorch peak reserved memory: `{payload['max_peak_reserved_gib']:.2f}` GiB.",
        f"Minimum final free memory: `{payload['min_free_at_end_gib']:.2f}` GiB.",
        "",
        "Limitations:",
    ])
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    payload = build_payload(args.run_root)
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    args.output_stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    args.output_stem.with_suffix(".md").write_text(render_markdown(payload))
    print(json.dumps({
        "total_probe_runtime_seconds": payload["total_probe_runtime_seconds"],
        "max_peak_reserved_gib": payload["max_peak_reserved_gib"],
        "min_free_at_end_gib": payload["min_free_at_end_gib"],
        "projected_full_runtime_minutes": payload["projected_full_runtime_minutes"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
