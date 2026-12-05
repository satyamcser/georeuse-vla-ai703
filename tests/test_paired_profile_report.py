import json
import tempfile
import unittest
from pathlib import Path

from analysis.stage1_paired_profile_report import (
    ROOT,
    build_payload,
    expected_cases,
    validate_queries,
)


def valid_rows():
    rows = []
    for task in (0, 1, 2, 9):
        for index in range(5):
            rows.append({
                "task_id": task, "task_query_index": index,
                "process_query_index": len(rows), "elapsed_ms": 100.0,
                "excluded_warmup": len(rows) < 3 or index < 2,
            })
    return rows


class PairedProfileValidationTests(unittest.TestCase):
    def test_balanced_case_order(self):
        cases = expected_cases()
        self.assertEqual(len(cases), 12)
        for seed in (7, 11, 13):
            labels = [label for _, label, case_seed in cases if case_seed == seed]
            self.assertEqual(labels.count("official"), 2)
            self.assertEqual(labels.count("georeuse"), 2)
            self.assertEqual(labels[0], labels[-1])

    def test_complete_query_trace(self):
        grouped = validate_queries(valid_rows())
        self.assertEqual(list(grouped), [0, 1, 2, 9])
        self.assertEqual(sum(len(rows) for rows in grouped.values()), 20)

    def test_rejects_corrupted_or_missing_queries(self):
        for key, value in (
            ("process_query_index", 99), ("task_query_index", 99),
            ("excluded_warmup", True), ("elapsed_ms", float("nan")), ("elapsed_ms", 0.0),
        ):
            with self.subTest(key=key):
                rows = valid_rows()
                rows[-1][key] = value
                with self.assertRaises(ValueError):
                    validate_queries(rows)
        with self.assertRaises(ValueError):
            validate_queries(valid_rows()[:-5])

    def test_complete_batch_and_changed_gpu(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            root = Path(temporary)
            (root / "exit_code.txt").write_text("0\n")
            (root / "gpu.txt").write_text("0\n")
            (root / "host.txt").write_text("test-host\n")
            (root / "profile_trace_mode.txt").write_text("production\n")
            for case, label, seed in expected_cases():
                directory = root / case
                directory.mkdir()
                manifest = {
                    "label": label, "seed": seed, "tasks": [0, 1, 2, 9],
                    "cuda_visible_devices": "0", "transport_source_sha256": "test-source",
                    "mode": "off" if label == "official" else (
                        "kv-transport-inline-filter-dynamic-wrist-risk"
                    ),
                }
                (directory / "query_timing.manifest.json").write_text(json.dumps(manifest))
                (directory / "gpu_before.csv").write_text("0, GPU-test, 49000, 0\n")
                rows = valid_rows()
                for row in rows:
                    row["elapsed_ms"] = 100.0 if label == "official" else 90.0
                (directory / "query_timing.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
                metric = (
                    "Average time per step: 200.0 ms, Control Frequency: 40.0 Hz, "
                    "Token Reusing Ratio (Primary): 30.0 %, , "
                    "Token Reusing Ratio (Wrist): 32.0 %\nSuccess: True\n"
                )
                (directory / "stdout.log").write_text(metric * 4)
            payload = build_payload(root)
            self.assertEqual(payload["profile_trace_mode"], "production")
            self.assertEqual(payload["aggregate"]["official"]["episodes"], 24)
            self.assertEqual(payload["aggregate"]["georeuse"]["successes"], 24)
            self.assertIn("trace writes were disabled", payload["limitations"][-1])
            self.assertAlmostEqual(payload["matched_mean_delta_ms"], -10.0)
            self.assertEqual(payload["temporal_frame_protocol"], "faithful-upstream")
            manifest["temporal_frame_trace"] = "diagnostic.jsonl"
            manifest_path = directory / "query_timing.manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Temporal diagnostic"):
                build_payload(root)
            manifest["temporal_frame_trace"] = None
            manifest["cache_slot_trace"] = "slot-diagnostic.jsonl"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Cache-slot diagnostic"):
                build_payload(root)
            manifest["cache_slot_trace"] = None
            manifest["vision_boundary_trace"] = "vision-diagnostic.jsonl"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Cache-slot diagnostic"):
                build_payload(root)
            manifest["vision_boundary_trace"] = None
            manifest["frame_coherence_trace"] = "frames.jsonl"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Frame coherence diagnostic"):
                build_payload(root)
            manifest["frame_coherence_trace"] = None
            manifest["sensor_origin_trace"] = "origins.jsonl"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Sensor-origin"):
                build_payload(root)
            manifest["sensor_origin_trace"] = None
            manifest["decoder_boundary_trace"] = "decoder.jsonl"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Decoder diagnostic"):
                build_payload(root)
            manifest["decoder_boundary_trace"] = None
            manifest["temporal_frame_protocol"] = "cache-epoch"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Temporal protocol changed"):
                build_payload(root)
            for case, _, _ in expected_cases():
                path = root / case / "query_timing.manifest.json"
                data = json.loads(path.read_text())
                data["temporal_frame_protocol"] = "cache-epoch"
                path.write_text(json.dumps(data))
            self.assertEqual(build_payload(root)["temporal_frame_protocol"], "cache-epoch")
            (directory / "gpu_before.csv").write_text("0, GPU-changed, 49000, 0\n")
            with self.assertRaisesRegex(ValueError, "physical GPU changed"):
                build_payload(root)
            (root / "exit_code.txt").write_text("3\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                build_payload(root)


if __name__ == "__main__":
    unittest.main()
