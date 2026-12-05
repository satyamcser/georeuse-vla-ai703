import json
import unittest

from analysis.stage1_matched_case_handoff import LABELS, validate_case_handoff
from analysis.stage1_matched_case_receipt import (
    REQUIRED_FILES,
    SUPERVISOR_CASE_FIELDS,
    build_case_receipt,
    snapshot_evidence_manifest,
)
from analysis.stage1_matched_timing_report import report_frozen_comparison
from analysis.stage1_matched_memory import MEMORY_FILE, MEMORY_SCOPE
from test_baseline_private_entry import consumption_fixture, fixture as private_fixture, invoke, private
from test_stage1_matched_case_handoff import digest, encode, fixture


def evidence_fixture(book, label):
    index = LABELS.index(label)
    case = book["cases"][label]
    observation = {
        "schema": "stage1-matched-supervisor-observation-v1",
        "label": label,
        "protocol_sha256": digest(encode(book)),
        "host": book["host"],
        "physical_uuid": book["physical_uuid"],
        "run_root": case["run_root"],
        "private_checkpoint_root": case["private_checkpoint_root"],
        "preparation_sha256": case["preparation_sha256"],
        "runner_pid": 101 + index,
        "runner_returncode": 0,
        "own_runner_exited": True,
        "timed_out": False,
        "gpu_release_verified": True,
        "errors": [],
        "started_at_epoch": 1050 + index * 200,
        "runner_exited_at_epoch": 1190 + index * 200,
        "post_exit": {
            "host": book["host"],
            "physical_uuid": book["physical_uuid"],
            "compute_pids": [],
            "observed_at_epoch": 1195 + index * 200,
        },
    }
    files = {
        "case.json": encode({key: val for key, val in case.items() if key not in SUPERVISOR_CASE_FIELDS}),
        "entry-status.json": encode({
            "evaluation_completed": True,
            "evidence_valid": True,
            "observer_status": {"label": label, "valid": True, "closed": True},
        }),
        "private-entry-status.json": encode({
            "connection_evidence_valid": True, "checkpoint_consumption_verified": True,
            "closed": True, "reads": 2,
        }),
        "queries.jsonl": b"{}\n",
        "query-source-pins.json": f"fixture source pins {index}".encode(),
        "timing-report.json": encode({
            "label": label, "seed": case["seed"], "episode_records": case["episode_records"],
            "trace_contract_valid": True,
        }),
    }
    return observation, files


def close_case(book, label, previous, observation, files, *, manifest=None, verified=None):
    protocol = encode(book)
    raw_observation = encode(observation)
    raw_manifest = encode(manifest if manifest is not None else {
        name: digest(raw) for name, raw in files.items()
    })
    if verified is None:
        verified = 1200 + LABELS.index(label) * 200
    return build_case_receipt(
        protocol, digest(protocol), label, previous,
        observation_bytes=raw_observation, observation_sha256=digest(raw_observation),
        manifest_bytes=raw_manifest, manifest_sha256=digest(raw_manifest),
        mirrored=files, clock=lambda: verified,
    )


class MatchedCaseReceiptTests(unittest.TestCase):
    def setUp(self):
        self.book = fixture()
        self.label = LABELS[0]
        self.observation, self.files = evidence_fixture(self.book, self.label)

    def close(self, **kwargs):
        return close_case(self.book, self.label, {}, self.observation, self.files, **kwargs)

    def test_three_verified_receipts_bind_sequential_handoffs_and_trace_hashes(self):
        raw = encode(self.book)
        preceding = {}
        for label in LABELS:
            observation, files = evidence_fixture(self.book, label)
            check = validate_case_handoff(
                raw, digest(raw), label, preceding, now=observation["started_at_epoch"],
            )
            self.assertTrue(check["handoff_valid"])
            self.assertFalse(check["gpu_launch_authorized"])
            preceding[label] = close_case(self.book, label, preceding, observation, files)
            receipt, receipt_sha, manifest = preceding[label]
            self.assertEqual(digest(receipt), receipt_sha)
            self.assertEqual(json.loads(receipt)["supervisor_observation_sha256"], digest(encode(observation)))
            self.assertEqual(json.loads(manifest)["queries.jsonl"], digest(files["queries.jsonl"]))

    def test_private_entry_evidence_files_drive_all_three_receipts_and_report(self):
        files_by_case, manifests, receipts = {}, {}, {}
        self.book["memory_scope"] = MEMORY_SCOPE
        input_manifest = None
        for label in LABELS:
            with private_fixture(cache=label == "cache", georeuse=label == "georeuse") as f:
                reference, runtime_status = consumption_fixture(f)
                f.options.update(
                    allow_georeuse=label == "georeuse",
                    consumption_reference=reference,
                    runtime_status=runtime_status,
                    expected_setup_sources=private.private_source_pins(
                        f.f.upstream, f.endpoints, f.reader, runtime_status,
                    ),
                )
                case = f.options["case"]
                case.update(
                    task_suite_name=f.f.args.task_suite_name,
                    defer_geometry_correspondence=label == "georeuse",
                )
                states = encode({"state_fingerprints": f.options["expected_states"]})
                expected_pins = (json.dumps(
                    f.options["expected_query_sources"], indent=2, sort_keys=True,
                ) + "\n").encode()
                if input_manifest is None:
                    input_manifest = states
                    self.book["input_manifest_sha256"] = digest(states)
                    self.book["matched"].update({key: case[key] for key in self.book["matched"]})
                self.assertEqual(states, input_manifest)
                self.assertEqual(invoke(f), 0)
                files = {
                    path.relative_to(f.f.root).as_posix(): path.read_bytes()
                    for path in f.f.root.rglob("*") if path.is_file()
                }
                self.assertLessEqual(REQUIRED_FILES, files.keys())
                self.assertEqual(files["query-source-pins.json"], expected_pins)
                raw_manifest, manifest_pin = snapshot_evidence_manifest(f.f.root, f.f.parent)
                self.assertEqual(digest(raw_manifest), manifest_pin)
                manifests[label] = json.loads(raw_manifest)
                if label == "full-inference":
                    (f.f.root / "unexpected-link").symlink_to(f.f.root / "case.json")
                    with self.assertRaisesRegex(ValueError, "without symlinks"):
                        snapshot_evidence_manifest(f.f.root, f.f.parent)
                files_by_case[label] = files
                self.book["cases"][label].update(
                    case, query_source_pins_sha256=digest(expected_pins),
                )
        raw = encode(self.book)
        memory = {}
        for label, files in files_by_case.items():
            observation, _ = evidence_fixture(self.book, label)
            memory[label] = encode({
                "scope": MEMORY_SCOPE, "device": "cuda:0", "label": label,
                "protocol_sha256": digest(raw), "physical_uuid": self.book["physical_uuid"],
                "runner_pid": observation["runner_pid"],
                "peak_allocated_bytes": 1024, "peak_reserved_bytes": 2048,
            })
            files[MEMORY_FILE] = memory[label]
            manifests[label][MEMORY_FILE] = digest(memory[label])
            receipts[label] = close_case(
                self.book, label, receipts, observation, files, manifest=manifests[label],
            )
        def report_with_memory(payloads):
            return report_frozen_comparison(
                raw, digest(raw), receipts,
                {label: files["queries.jsonl"] for label, files in files_by_case.items()},
                {label: files["query-source-pins.json"] for label, files in files_by_case.items()},
                input_manifest, now=1800, memory_bytes=payloads,
            )

        report = report_with_memory(memory)
        self.assertEqual(report["planned_pairs"], 4)
        self.assertEqual(set(report["conditions"]), set(LABELS))
        self.assertEqual(report["cuda_memory"]["georeuse"]["peak_allocated_bytes"], 1024)
        with self.assertRaisesRegex(ValueError, "Mirrored CUDA allocator record differs"):
            report_with_memory({**memory, "georeuse": memory["cache"]})

    def test_initialization_witness_cannot_stand_in_for_comparison_exit(self):
        self.observation = {
            "started_at_epoch": 1050, "runner_exit_verified": True, "runner_returncode": 0,
            "gpu_release_verified": True,
        }
        with self.assertRaisesRegex(ValueError, "Owned runner exit"):
            self.close()

    def test_refuses_occupied_foreign_or_premature_release(self):
        for field, value in (
            ("compute_pids", [43]),
            ("physical_uuid", "GPU-7"),
            ("host", "143.248.201.81"),
            ("observed_at_epoch", 1189),
        ):
            self.observation, self.files = evidence_fixture(self.book, self.label)
            self.observation["post_exit"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "GPU release observation"):
                self.close()

    def test_refuses_missing_changed_and_noncanonical_mirror_files(self):
        manifest = {name: digest(raw) for name, raw in self.files.items()}
        self.files["queries.jsonl"] += b" "
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.close(manifest=manifest)
        del self.files["queries.jsonl"]
        with self.assertRaisesRegex(ValueError, "evidence file set"):
            self.close()
        _, self.files = evidence_fixture(self.book, self.label)
        self.files["../elsewhere"] = b"fixture"
        with self.assertRaisesRegex(ValueError, "relative evidence path"):
            self.close()

    def test_refuses_mismatched_claim_even_when_mirror_hashes_match(self):
        for file, field, value, message in (
            ("case.json", "initial_state_indices", [False], "frozen declaration"),
            ("private-entry-status.json", "reads", True, "checkpoint consumption"),
            ("entry-status.json", "evidence_valid", False, "checkpoint consumption"),
            ("timing-report.json", "episode_records", 2, "complete timing"),
        ):
            _, self.files = evidence_fixture(self.book, self.label)
            self.files[file] = encode({**json.loads(self.files[file]), field: value})
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, message):
                self.close()

    def test_refuses_skipped_case_and_invalid_receipt_chronology(self):
        observation, files = evidence_fixture(self.book, "cache")
        with self.assertRaisesRegex(ValueError, "preceding conditions"):
            close_case(self.book, "cache", {}, observation, files)
        with self.assertRaisesRegex(ValueError, "precedes observed GPU release"):
            self.close(verified=1190)
        with self.assertRaisesRegex(ValueError, "case chronology"):
            self.close(verified=1700)


if __name__ == "__main__":
    unittest.main()
