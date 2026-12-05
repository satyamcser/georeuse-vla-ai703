import copy
import hashlib
import json
import unittest

from analysis.stage1_matched_case_handoff import LABELS, validate_case_handoff
from analysis.stage1_matched_case_inputs import bind_case_inputs


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True).encode()


def fixture():
    matched = {
        "task_suite_name": "libero_spatial", "seed": 7, "task_ids": [0],
        "initial_state_indices": [0], "num_trials_per_task": 1, "episode_records": 1,
    }
    cases = {}
    for index, label in enumerate(LABELS):
        geo = label == "georeuse"
        cases[label] = {
            **copy.deepcopy(matched),
            "label": label,
            "use_vla_cache": label != "full-inference",
            "temporal_frame_protocol": "cache-epoch" if geo else "faithful-upstream",
            "georeuse_cache_mode": "kv-transport-inline-filter-dynamic-wrist-risk" if geo else "off",
            "defer_geometry_correspondence": geo,
            "run_root": f"/rhome/satyam/projects/georeuse-vla/runs/test-case-{index}",
            "private_checkpoint_root": f"/rhome/satyam/projects/georeuse-vla/runs/test-copy-{index}",
            "preparation_sha256": digest(f"fixture preparation {index}".encode()),
            "upper_bound_seconds": 600,
            "query_source_pins_sha256": digest(f"fixture source pins {index}".encode()),
        }
    return {
        "schema": "stage1-matched-handoff-v1", "scope": "engineering-smoke",
        "order": list(LABELS), "host": "143.248.201.80",
        "physical_uuid": "GPU-01234567-89ab-0123-4567-89abcdef0123",
        "declared_at_epoch": 1000, "deadline_epoch": 4000,
        "timing": {
            "boundary": "get_action", "clock": "perf_counter_ns",
            "synchronize": "before-and-after", "process_warmup_queries": 3,
            "task_warmup_queries": 2,
        },
        "checkpoint_manifest_sha256": "0" * 64,
        "input_manifest_sha256": "1" * 64,
        "matched": matched,
        "cases": cases,
    }


def receipt(book, label, *, query_bytes=None, **overrides):
    index = LABELS.index(label)
    case = book["cases"][label]
    manifest = encode({"queries.jsonl": digest(label.encode() if query_bytes is None else query_bytes)})
    row = {
        "schema": "stage1-matched-case-receipt-v1",
        "label": label, "protocol_sha256": digest(encode(book)),
        "host": book["host"], "physical_uuid": book["physical_uuid"],
        "run_root": case["run_root"], "private_checkpoint_root": case["private_checkpoint_root"],
        "preparation_sha256": case["preparation_sha256"],
        "runner_pid": 111 + index, "runner_returncode": 0, "own_runner_exited": True,
        "gpu_released": True, "connection_evidence_valid": True,
        "started_at_epoch": 1050 + index * 200, "runner_exited_at_epoch": 1190 + index * 200,
        "verified_at_epoch": 1200 + index * 200,
        "mirrored_evidence_manifest_sha256": digest(manifest),
    }
    row.update(overrides)
    raw = encode(row)
    return raw, digest(raw), manifest


def check(book, label="full-inference", previous=None, *, now=1500):
    raw = encode(book)
    return validate_case_handoff(raw, digest(raw), label, previous or {}, now=now)


class MatchedCaseHandoffTests(unittest.TestCase):
    def test_case_input_binder_rejects_state_case_source_and_preparation_drift(self):
        book = fixture()
        label = "full-inference"
        case = book["cases"][label]
        checkpoint = {"source": "/rhome/satyam/projects/georeuse-vla/checkpoints/official",
                      "source_files": {"config.json": {"sha256": "a" * 64}}}
        preparation = {
            "valid": True, "plan": {**checkpoint, "staging_root": case["private_checkpoint_root"]},
        }
        state_path = "/rhome/satyam/projects/georeuse-vla/initial-states/task0"
        inputs = {
            "initial_state_files": {"0": state_path},
            "initial_state_file_pins": {state_path: "1" * 64},
            "state_fingerprints": {"0": [{"shape": [4], "dtype": "float64", "sha256": "2" * 64}]},
        }
        query_pins = {"/rhome/satyam/projects/georeuse-vla/repo/query.py": "3" * 64}
        case["preparation_sha256"] = digest(encode(preparation))
        case["query_source_pins_sha256"] = digest(
            (json.dumps(query_pins, sort_keys=True, indent=2) + "\n").encode(),
        )
        book["checkpoint_manifest_sha256"] = digest(encode(checkpoint))
        book["input_manifest_sha256"] = digest(encode(inputs))
        options = {
            "case": {key: case[key] for key in (
                "task_suite_name", "seed", "task_ids", "initial_state_indices",
                "num_trials_per_task", "episode_records", "label", "use_vla_cache",
                "temporal_frame_protocol", "georeuse_cache_mode", "defer_geometry_correspondence",
            )},
            "evidence_root": case["run_root"] + "/evidence",
            "initial_state_files": inputs["initial_state_files"],
            "input_file_pins": inputs["initial_state_file_pins"],
            "expected_states": inputs["state_fingerprints"],
            "expected_query_sources": query_pins,
        }

        def bind(**changes):
            raw = encode(book)
            kwargs = {
                "preparation_bytes": encode(preparation),
                "checkpoint_manifest_bytes": encode(checkpoint),
                "input_manifest_bytes": encode(inputs),
                "private_options": options,
                "now": 1050,
            }
            return bind_case_inputs(raw, digest(raw), label, {}, **{**kwargs, **changes})

        self.assertEqual(bind()["prepared"], preparation)
        for field, modified, error in (
            ("case", {**options["case"], "use_vla_cache": 0}, "Evaluator options"),
            ("evidence_root", case["run_root"] + "/../foreign", "evidence must stay"),
            ("expected_states", {"0": []}, "initial states"),
            ("expected_query_sources", {next(iter(query_pins)): "4" * 64}, "timing sources"),
            ("prepared", preparation, "only by the pinned record"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                bind(private_options={**options, field: modified})
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            bind(preparation_bytes=encode(preparation) + b" ")
        preparation["plan"]["staging_root"] = book["cases"]["cache"]["private_checkpoint_root"]
        case["preparation_sha256"] = digest(encode(preparation))
        with self.assertRaisesRegex(ValueError, "frozen private checkpoint root"):
            bind()

    def test_complete_offline_progression_keeps_live_authorization_separate(self):
        book = fixture()
        preceding = {}
        for label in LABELS:
            result = check(book, label, preceding)
            self.assertEqual(result["previous_conditions"], list(preceding))
            self.assertTrue(result["handoff_valid"])
            self.assertFalse(result["gpu_launch_authorized"])
            self.assertFalse(result["stage1_exit_certified"])
            preceding[label] = receipt(book, label)

    def test_refuses_skipped_later_and_duplicate_receipts(self):
        book = fixture()
        receipt_full = receipt(book, "full-inference")
        receipt_cache = receipt(book, "cache")
        for label, preceding in (
            ("georeuse", {"cache": receipt_cache}),
            ("cache", {}),
            ("cache", {"full-inference": receipt_full, "cache": receipt_cache}),
            ("full-inference", {"full-inference": receipt_full}),
        ):
            with self.subTest(label=label, preceding=tuple(preceding)), self.assertRaisesRegex(
                ValueError, "preceding conditions"
            ):
                check(book, label, preceding)

    def test_refuses_changed_bytes_even_when_receipt_fields_look_valid(self):
        book = fixture()
        raw, sha, manifest = receipt(book, "full-inference")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            check(book, "cache", {"full-inference": (raw + b" ", sha, manifest)})
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            check(book, "cache", {"full-inference": (raw, sha, manifest + b" ")})
        raw_protocol = encode(book)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            validate_case_handoff(raw_protocol + b" ", digest(raw_protocol), "full-inference", {}, now=1500)

    def test_refuses_unverified_exit_release_failed_or_foreign_result(self):
        book = fixture()
        for field, value in (
            ("own_runner_exited", False),
            ("gpu_released", False),
            ("runner_returncode", 1),
            ("runner_returncode", False),
            ("connection_evidence_valid", False),
            ("host", "143.248.201.81"),
            ("physical_uuid", "GPU-ffffffff-89ab-0123-4567-89abcdef0123"),
            ("protocol_sha256", "0" * 64),
            ("preparation_sha256", book["cases"]["cache"]["preparation_sha256"]),
            ("run_root", book["cases"]["cache"]["run_root"]),
        ):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "release evidence"):
                check(book, "cache", {"full-inference": receipt(book, "full-inference", **{field: value})})

    def test_refuses_unproven_chronology_or_retry_that_cannot_fit(self):
        book = fixture()
        with self.assertRaisesRegex(ValueError, "do not fit"):
            check(book, now=2300)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            check(book, "georeuse", {
                "full-inference": receipt(book, "full-inference"),
                "cache": receipt(book, "cache"),
            }, now=3500)
        with self.assertRaisesRegex(ValueError, "case chronology"):
            check(book, "georeuse", {
                "full-inference": receipt(book, "full-inference"),
                "cache": receipt(book, "cache", started_at_epoch=1195),
            })
        with self.assertRaisesRegex(ValueError, "case chronology"):
            check(book, "cache", {"full-inference": receipt(book, "full-inference", verified_at_epoch=1550)})
        with self.assertRaisesRegex(ValueError, "case chronology"):
            check(book, "cache", {"full-inference": receipt(book, "full-inference", verified_at_epoch=1185)})
        with self.assertRaisesRegex(ValueError, "case chronology"):
            check(book, "cache", {"full-inference": receipt(book, "full-inference", runner_pid=False)})

    def test_refuses_baseline_intervention_or_input_drift(self):
        for label, field, value in (
            ("cache", "temporal_frame_protocol", "cache-epoch"),
            ("full-inference", "use_vla_cache", 0),
            ("cache", "defer_geometry_correspondence", True),
            ("georeuse", "initial_state_indices", [1]),
            ("georeuse", "task_ids", [False]),
            ("cache", "seed", 11),
        ):
            book = fixture()
            book["cases"][label][field] = value
            with self.subTest(label=label, field=field), self.assertRaisesRegex(ValueError, "matched input"):
                check(book)

    def test_refuses_duplicate_preparation_shared_root_or_unapproved_gpu(self):
        for field, value in (
            ("run_root", "private_checkpoint_root"),
            ("private_checkpoint_root", "private_checkpoint_root"),
            ("preparation_sha256", "preparation_sha256"),
        ):
            book = fixture()
            book["cases"]["cache"][field] = book["cases"]["full-inference"][value]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Distinct run"):
                check(book)
        book = fixture()
        book["host"] = "143.248.201.66"
        with self.assertRaisesRegex(ValueError, "permitted host"):
            check(book)
        book = fixture()
        book["physical_uuid"] = "0"
        with self.assertRaisesRegex(ValueError, "physical GPU UUID"):
            check(book)


if __name__ == "__main__":
    unittest.main()
