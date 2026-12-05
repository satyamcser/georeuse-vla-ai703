import json
import tempfile
import unittest
from pathlib import Path

from analysis.stage1_memory_probe_report import build_payload, render_markdown
from analysis.stage1_paired_profile_report import ROOT


def valid_rows():
    rows = []
    for task in (0, 1, 2, 9):
        for index in range(4):
            rows.append({
                "task_id": task,
                "task_query_index": index,
                "process_query_index": len(rows),
                "elapsed_ms": 100.0 + task,
                "excluded_warmup": len(rows) < 3 or index < 2,
            })
    return rows


def write_case(root: Path, case_name: str, label: str) -> None:
    case_dir = root / case_name
    case_dir.mkdir()
    manifest = {
        "label": label,
        "seed": 7,
        "tasks": [0, 1, 2, 9],
        "cuda_visible_devices": "0",
        "transport_source_sha256": "test-source",
        "mode": "off" if label == "official" else (
            "kv-transport-inline-filter-dynamic-wrist-risk"
        ),
    }
    (case_dir / "query_timing.manifest.json").write_text(json.dumps(manifest))
    (case_dir / "gpu_before.csv").write_text("0, GPU-test, 24576, 0\n")
    (case_dir / "query_timing.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in valid_rows())
    )
    memory = {
        "completed": True,
        "runner_elapsed_seconds": 120.0 if label == "official" else 150.0,
        "peak_allocated_bytes": 18 * 1024 ** 3,
        "peak_reserved_bytes": 20 * 1024 ** 3,
        "free_bytes_at_end": 3 * 1024 ** 3,
        "total_bytes": 24 * 1024 ** 3,
        "scope": "allocator scope",
    }
    (case_dir / "query_timing.memory.json").write_text(json.dumps(memory))
    metric = (
        "Average time per step: 200.0 ms, Control Frequency: 40.0 Hz, "
        "Token Reusing Ratio (Primary): 30.0 %, , "
        "Token Reusing Ratio (Wrist): 32.0 %\nSuccess: True\n"
    )
    (case_dir / "stdout.log").write_text(metric * 4)


class Stage1MemoryProbeReportTests(unittest.TestCase):
    def test_complete_probe_payload(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            root = Path(temporary)
            (root / "exit_code.txt").write_text("0\n")
            (root / "memory_fit_probe.txt").write_text("true\n")
            (root / "minimum_free_mib.txt").write_text("23000\n")
            (root / "gpu.txt").write_text("0\n")
            (root / "host.txt").write_text("test-host\n")
            write_case(root, "case-00-official-seed-7", "official")
            write_case(root, "case-01-georeuse-seed-7", "georeuse")

            payload = build_payload(root)
            self.assertEqual(payload["total_probe_runtime_seconds"], 270.0)
            self.assertEqual(payload["projected_full_runtime_minutes"], 27.0)
            self.assertEqual(payload["max_peak_reserved_gib"], 20.0)
            self.assertEqual(payload["min_free_at_end_gib"], 3.0)
            markdown = render_markdown(payload)
            self.assertIn("RTX 3090 Memory-Fit Probe", markdown)
            self.assertIn("Projected 12-case full-batch runtime", markdown)

    def test_rejects_failed_or_non_probe_run(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            root = Path(temporary)
            (root / "exit_code.txt").write_text("0\n")
            (root / "memory_fit_probe.txt").write_text("false\n")
            with self.assertRaisesRegex(ValueError, "not marked"):
                build_payload(root)


if __name__ == "__main__":
    unittest.main()
