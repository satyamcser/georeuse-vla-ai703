import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from analysis.stage1_baseline_timing_report import (
    ROOT,
    latency_summary,
    main,
    strict_json,
    validate_trace,
)
from analysis.stage1_matched_timing_report import (
    report_frozen_comparison,
    validate_georeuse_trace,
    validate_matched_traces,
)
from georeuse.experiments.baseline_query_timing import (
    loaded_function_pins,
    state_fingerprint,
)
from test_baseline_query_timing import fixture, install, run_task
from test_stage1_matched_case_handoff import digest, encode, fixture as handoff_fixture
from test_stage1_matched_case_receipt import close_case, evidence_fixture


def captured_case(cache=False, tasks=(0, 1), *, georeuse=False):
    upstream, cfg, suite, states, *_ = fixture(cache=cache)
    pins = loaded_function_pins(upstream)
    state_pins = {
        str(task): [state_fingerprint(state) for state in states] for task in tasks
    }
    label = "georeuse" if georeuse else ("cache" if cache else "full-inference")
    case = {
        "label": label,
        "seed": 7,
        "use_vla_cache": cache,
        "task_ids": list(tasks),
        "initial_state_indices": [0, 1],
        "num_trials_per_task": 2,
        "episode_records": 2 * len(tasks),
        "temporal_frame_protocol": "faithful-upstream",
        "georeuse_cache_mode": "off",
    }
    if georeuse:
        case.update(
            temporal_frame_protocol="cache-epoch",
            georeuse_cache_mode="kv-transport-inline-filter-dynamic-wrist-risk",
            defer_geometry_correspondence=True,
        )
    controller, sink = install(upstream, label=label)
    for task in tasks:
        run_task(upstream, cfg, suite, task)
    controller.close()
    return (
        [json.loads(line) for line in sink.getvalue().splitlines()],
        case,
        pins,
        state_pins,
    )


class BaselineTimingReportTests(unittest.TestCase):
    def test_both_modes_actual_observer_and_pinned_task_ast(self):
        for cache in (False, True):
            with self.subTest(cache=cache):
                report = validate_trace(*captured_case(cache))
                self.assertTrue(report["trace_contract_valid"])
                self.assertFalse(report["stage1_exit_certified"])
                self.assertEqual(report["episode_records"], 4)
                self.assertEqual(report["successes"], 2)
                self.assertEqual(report["unique_task_initial_state_indices"], 4)
                self.assertEqual(report["all_queries"]["queries"], 8)
                self.assertEqual(report["warmed_queries"]["queries"], 3)
                self.assertEqual(report["excluded_warmup_queries"], 5)
                self.assertEqual(
                    [row["success"] for row in report["episodes"]],
                    [True, False, True, False],
                )

    def test_georeuse_uses_same_denominators_and_checks_explicit_candidate(self):
        rows, case, pins, states = captured_case(cache=True, georeuse=True)
        report = validate_georeuse_trace(rows, case, pins, states)
        cache = validate_trace(*captured_case(cache=True))
        for key in ("episodes", "episode_records", "successes", "all_queries", "warmed_queries"):
            self.assertEqual(report[key], cache[key])
        with self.assertRaises(ValueError):
            validate_trace(rows, case, pins, states)
        for field, value in (
            ("use_vla_cache", False),
            ("defer_geometry_correspondence", False),
            ("temporal_frame_protocol", "faithful-upstream"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_georeuse_trace(rows, {**case, field: value}, pins, states)
        failed = copy.deepcopy(rows)
        failed[0]["succeeded"] = False
        with self.assertRaises(ValueError):
            validate_georeuse_trace(failed, case, pins, states)

    def test_matched_traces_keep_failed_episodes_and_empty_warmup_pairs(self):
        full, official, geo = captured_case(), captured_case(cache=True), captured_case(
            cache=True, georeuse=True
        )
        traces, cases, pins = (
            {row[1]["label"]: row[index] for row in (full, official, geo)}
            for index in range(3)
        )
        report = validate_matched_traces(traces, cases, pins, full[3])
        self.assertEqual(report["planned_pairs"], 4)
        self.assertEqual(report["pairs_without_warmed_delta"], 2)
        self.assertEqual(report["paired_episode_warmed_delta"]["pairs"], 2)
        self.assertEqual(report["paired_episode_warmed_delta"]["mean_ms"], 0.0)
        self.assertEqual(report["episodes"][1]["success"],
                         {"full-inference": False, "cache": False, "georeuse": False})
        cases["georeuse"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "matched episode identities"):
            validate_matched_traces(traces, cases, pins, full[3])

    def test_frozen_comparison_checks_all_receipts_and_mirrored_trace_bytes(self):
        full, official, geo = captured_case(), captured_case(cache=True), captured_case(
            cache=True, georeuse=True
        )
        book = handoff_fixture()
        inputs = encode({"state_fingerprints": full[3]})
        book["input_manifest_sha256"] = digest(inputs)
        traces, source_pins, receipts = {}, {}, {}
        for rows, case, pins, _ in (full, official, geo):
            label = case["label"]
            book["matched"].update({key: case[key] for key in book["matched"] if key in case})
            book["cases"][label].update(case)
            traces[label] = b"".join(encode(row) + b"\n" for row in rows)
            source_pins[label] = (json.dumps(pins, indent=2, sort_keys=True) + "\n").encode()
            book["cases"][label]["query_source_pins_sha256"] = digest(source_pins[label])
        for rows, case, pins, states in (full, official, geo):
            label = case["label"]
            validate = validate_georeuse_trace if label == "georeuse" else validate_trace
            observation, files = evidence_fixture(book, label)
            files.update({
                "queries.jsonl": traces[label],
                "query-source-pins.json": source_pins[label],
                "timing-report.json": encode(validate(rows, case, pins, states)),
            })
            receipts[label] = close_case(book, label, receipts, observation, files)
        raw_protocol = encode(book)

        def report(**overrides):
            args = {
                "protocol_bytes": raw_protocol, "protocol_sha256": digest(raw_protocol),
                "receipts": receipts, "trace_bytes": traces, "source_pin_bytes": source_pins,
                "input_manifest": inputs, "now": 1800,
            }
            return report_frozen_comparison(**{**args, **overrides})

        result = report()
        self.assertEqual(result["physical_uuid"], book["physical_uuid"])
        self.assertEqual(result["matched_protocol_sha256"], digest(raw_protocol))
        self.assertEqual(result["planned_pairs"], 4)
        self.assertEqual(result["pairs_without_warmed_delta"], 2)
        self.assertFalse(result["stage1_exit_certified"])

        for overrides, error in (
            ({"receipts": {"full-inference": receipts["full-inference"]}}, "preceding conditions"),
            ({"trace_bytes": {**traces, "georeuse": traces["georeuse"] + b" "}}, "Mirrored timing"),
            ({"source_pin_bytes": {**source_pins, "cache": source_pins["cache"] + b" "}}, "Frozen query"),
            ({"input_manifest": inputs + b" "}, "input declaration changed"),
        ):
            with self.subTest(changed=tuple(overrides)), self.assertRaisesRegex(ValueError, error):
                report(**overrides)

    def test_exact_quantiles_and_empty_denominators(self):
        summary = latency_summary([1, 2, 4, 8])
        self.assertEqual(summary["mean_ms"], 3.75)
        self.assertEqual(summary["p50_ms"], 3)
        self.assertAlmostEqual(summary["p95_ms"], 7.4)
        self.assertAlmostEqual(summary["p99_ms"], 7.88)
        self.assertEqual(latency_summary([])["queries"], 0)
        self.assertIsNone(latency_summary([])["p50_ms"])
        self.assertEqual(latency_summary([2])["p99_ms"], 2)

    def test_missing_duplicated_unclosed_and_failed_terminal_status(self):
        rows, *rest = captured_case()
        alternatives = [rows[:-1], rows + [rows[-1]]]
        for field, value in (
            ("closed", False),
            ("valid", False),
            ("errors", ["disk full"]),
            ("process_queries", 7),
            ("process_queries", True),
        ):
            changed = copy.deepcopy(rows)
            changed[-1][field] = value
            alternatives.append(changed)
        for changed in alternatives:
            with self.subTest(status=changed[-1]), self.assertRaises(ValueError):
                validate_trace(changed, *rest)

    def test_loaded_source_mismatch_or_missing_independent_pins(self):
        rows, case, pins, states = captured_case()
        for changed in ({}, {"relative.py": "a" * 64}, {next(iter(pins)): "0" * 64}):
            with self.subTest(pins=changed), self.assertRaises(ValueError):
                validate_trace(rows, case, changed, states)

    def test_wrong_case_modes_flags_protocol_trials_and_task_order(self):
        rows, case, pins, states = captured_case()
        changes = {
            "label": "cache",
            "seed": 13,
            "use_vla_cache": 0,
            "temporal_frame_protocol": "official-cache-epoch",
            "georeuse_cache_mode": "expanded",
            "num_trials_per_task": True,
            "initial_state_indices": [1, 0],
            "task_ids": [1, 0],
            "episode_records": 3,
        }
        for field, value in changes.items():
            changed = copy.deepcopy(case)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_trace(rows, changed, pins, states)

    def test_query_association_and_counters_are_strict(self):
        rows, *rest = captured_case()
        changes = {
            "task_id": True,
            "seed": 11,
            "episode_call_index": 1,
            "initial_state_index": 1,
            "process_query_index": 1,
            "task_query_index": 1,
            "episode_query_index": 1,
            "association_known": False,
            "timing_valid": False,
            "succeeded": False,
            "error_type": "RuntimeError",
            "excluded_warmup": False,
            "label": "cache",
        }
        for field, value in changes.items():
            changed = copy.deepcopy(rows)
            changed[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_trace(changed, *rest)

    def test_latency_rejects_bool_nonfinite_zero_negative_and_text(self):
        rows, *rest = captured_case()
        for value in (True, 0, -1, float("nan"), float("inf"), "1.0", None):
            changed = copy.deepcopy(rows)
            changed[0]["elapsed_ms"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_trace(changed, *rest)

    def test_mutated_duplicate_or_missing_state_pins_reject(self):
        rows, case, pins, states = captured_case()
        alternatives = [
            {},
            copy.deepcopy(states),
            copy.deepcopy(states),
            copy.deepcopy(states),
        ]
        alternatives[1]["0"][0]["sha256"] = "a" * 64
        alternatives[2]["0"][1] = alternatives[2]["0"][0]
        alternatives[3]["0"][0]["shape"] = [True]
        for changed in alternatives:
            with self.subTest(states=changed), self.assertRaises(ValueError):
                validate_trace(rows, case, pins, changed)

    def test_episode_query_count_and_outcome_are_not_inferred(self):
        rows, *rest = captured_case()
        for field, value in (
            ("success", 1),
            ("success", None),
            ("known", False),
            ("raised", True),
            ("query_index", 1),
        ):
            changed = copy.deepcopy(rows)
            changed[2][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_trace(changed, *rest)

    def test_rows_cannot_skip_repeat_reorder_or_change_schema(self):
        rows, *rest = captured_case()
        changed = copy.deepcopy(rows)
        changed[0]["unsupported"] = True
        for malformed in (
            rows[1:],
            rows[:2] + rows[3:],
            rows[:2] + [rows[0]] + rows[2:],
            [rows[1], rows[0]] + rows[2:],
            rows[:-3] + [rows[-1]],
            changed,
        ):
            with self.subTest(length=len(malformed)), self.assertRaises(ValueError):
                validate_trace(malformed, *rest)

    def test_zero_query_failed_episode_retained_with_empty_timing(self):
        rows, case, pins, states = captured_case(tasks=(0,))
        rows = rows[:3] + [rows[5], rows[6]]
        rows[3]["query_index"] = 0
        rows[-1]["process_queries"] = 2
        report = validate_trace(rows, case, pins, states)
        self.assertEqual(report["episode_records"], 2)
        self.assertEqual(report["successes"], 1)
        self.assertIsNone(report["episodes"][1]["all_queries"]["mean_ms"])
        self.assertIsNone(report["warmed_queries"]["p95_ms"])

    def test_result_and_inputs_do_not_share_mutable_state(self):
        inputs = captured_case()
        original = copy.deepcopy(inputs)
        report = validate_trace(*inputs)
        self.assertEqual(inputs, original)
        report["episodes"][0]["initial_state"]["shape"].clear()
        report["source_pins"].clear()
        self.assertEqual(inputs, original)

    def test_strict_json_rejects_duplicate_keys_and_nonstandard_numbers(self):
        for text in (
            '{"kind": "query", "kind": "timing_status"}',
            '{"x": NaN}',
            '{"x": Infinity}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                strict_json(text)
        self.assertEqual(strict_json('{"x": 1}'), {"x": 1})

    def test_cli_keeps_raw_inputs_and_never_overwrites_output(self):
        self.cli_case(invalid=False)

    def test_cli_preserves_negative_report_for_missing_status(self):
        self.cli_case(invalid=True)

    def test_cli_rejects_output_outside_project_before_reading_inputs(self):
        arguments = []
        for name in ("trace", "case", "source-pins", "state-pins"):
            arguments.extend([f"--{name}", str(ROOT / "does-not-exist")])
        arguments.extend(["--output", str(ROOT.parent / "outside-georeuse.json")])
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            main(arguments)
        self.assertEqual(error.exception.code, 2)

    def test_unknown_row_kind_missing_schema_and_malformed_inputs(self):
        rows, case, pins, states = captured_case()
        invalid_rows = [None, [], [1], copy.deepcopy(rows), copy.deepcopy(rows)]
        invalid_rows[3][0]["kind"] = "task_start"
        invalid_rows[4][-1].pop("closed")
        for changed in invalid_rows:
            with self.subTest(rows=changed), self.assertRaises(ValueError):
                validate_trace(changed, case, pins, states)
        with self.assertRaises(ValueError):
            validate_trace(rows, None, pins, states)

    def cli_case(self, invalid):
        rows, case, pins, states = captured_case()
        if invalid:
            rows.pop()
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            data = {
                "trace": "\n".join(json.dumps(row) for row in rows) + "\n",
                "case": json.dumps(case),
                "source-pins": json.dumps(pins),
                "state-pins": json.dumps(states),
            }
            arguments = []
            for name, value in data.items():
                path = root / name
                path.write_text(value)
                arguments.extend([f"--{name}", str(path)])
            output = root / "result.json"
            arguments.extend(["--output", str(output)])
            self.assertEqual(main(arguments), int(invalid))
            report = json.loads(output.read_text())
            self.assertEqual(report["trace_contract_valid"], not invalid)
            self.assertFalse(report["stage1_exit_certified"])
            self.assertEqual(len(report["input_sha256"]), 4)
            self.assertEqual({name: (root / name).read_text() for name in data}, data)
            saved = output.read_bytes()
            with self.assertRaises(FileExistsError):
                main(arguments)
            self.assertEqual(output.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
