"""Separate opt-in baseline entry integration; GPU launching is not provided."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
from pathlib import Path

LOCAL_ROOT = Path("/home/satyam/Documents/AI.703")
REMOTE_ROOT = Path("/rhome/satyam/projects/georeuse-vla")
TRACE_OPTIONS = (
    "temporal_frame_trace",
    "cache_slot_trace",
    "vision_boundary_trace",
    "decoder_boundary_trace",
    "frame_coherence_trace",
    "sensor_origin_trace",
    "vla_cache_selection_trace",
    "vla_cache_geometry_trace",
)
CANDIDATE_MODE = "kv-transport-inline-filter-dynamic-wrist-risk"
WRIST_THRESHOLDS = (
    "max_reuse_rate",
    "max_transport_rate",
    "max_collision_rate",
    "max_mean_pixel_displacement_px",
    "min_valid_correspondence_rate",
)


def function_pins(*functions):
    pins = {}
    for function in functions:
        seen = set()
        while function is not None:
            if id(function) in seen:
                raise ValueError("Cyclic entry callable chain")
            seen.add(id(function))
            path = inspect.getsourcefile(function)
            if path is None:
                raise ValueError("Entry requires Python callable source")
            source = Path(path).resolve()
            pins[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            function = getattr(function, "__wrapped__", None)
    return pins


def write_json(path, value):
    with path.open("x") as sink:
        json.dump(value, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")


def checked_pins(pins):
    from analysis.stage1_baseline_input_audit import file_pin
    from analysis.stage1_baseline_timing_report import require, sha256

    require(isinstance(pins, dict) and bool(pins), "Content/source pins are required")
    for path, digest in pins.items():
        require(
            isinstance(path, str) and Path(path).is_absolute() and sha256(digest),
            "Invalid pin",
        )
        require(
            file_pin(path, Path(path).resolve().parent)["sha256"] == digest,
            f"Content pin mismatch: {path}",
        )


def validate_options(args, case, root, *, allow_georeuse=False):
    from analysis.stage1_baseline_timing_report import integer, require

    require(isinstance(case, dict), "A predeclared baseline case is required")
    label = case.get("label")
    georeuse = label == "georeuse" and allow_georeuse is True
    require(georeuse or label in ("full-inference", "cache"), "Invalid case label")
    require(
        type(case.get("use_vla_cache")) is bool
        and case["use_vla_cache"] == (label != "full-inference"),
        "Case mode mismatch",
    )
    tasks, count = case.get("task_ids"), case.get("num_trials_per_task")
    require(
        isinstance(tasks, list)
        and bool(tasks)
        and all(integer(task) for task in tasks)
        and len(set(tasks)) == len(tasks),
        "Invalid task list",
    )
    require(
        integer(count, minimum=1)
        and case.get("initial_state_indices") == list(range(count))
        and all(integer(index) for index in case["initial_state_indices"]),
        "Invalid state indices",
    )
    require(integer(case.get("seed")), "Invalid seed")
    require(
        integer(case.get("episode_records")) and case["episode_records"] == count * len(tasks),
        "Planned episode denominator mismatch",
    )
    temporal = "cache-epoch" if georeuse else "faithful-upstream"
    mode = CANDIDATE_MODE if georeuse else "off"
    for name, expected in (
        ("use_vla_cache", case["use_vla_cache"]),
        ("seed", case["seed"]),
        ("task_ids", tasks),
        ("num_trials_per_task", count),
        ("temporal_frame_protocol", temporal),
        ("georeuse_cache_mode", mode),
        ("task_suite_name", "libero_spatial"),
        ("save_rollout_videos", False),
        ("load_in_8bit", False),
        ("load_in_4bit", False),
    ):
        actual = getattr(args, name, None)
        require(
            type(actual) is type(expected) and actual == expected,
            f"Unsupported baseline option: {name}",
        )
        if isinstance(expected, list):
            require(all(integer(item) for item in actual), f"Invalid integer list: {name}")
    require(
        case.get("temporal_frame_protocol") == temporal
        and case.get("georeuse_cache_mode") == mode
        and case.get("defer_geometry_correspondence", False) is georeuse
        and getattr(args, "defer_geometry_correspondence", False) is georeuse,
        "Unsupported case protocol",
    )
    require(
        all(
            getattr(args, name, None) is None
            for name in TRACE_OPTIONS
            if not (georeuse and name == "vla_cache_geometry_trace")
        ),
        "Diagnostic trace contamination",
    )
    if georeuse:
        require(
            getattr(args, "vla_cache_geometry_trace", None) == root / "geometry.jsonl"
            and args.vla_cache_geometry_trace.resolve() == root / "geometry.jsonl"
            and all(getattr(args, name, None) == "none" for name in (
                "vla_cache_geometry_trace_detail",
                "vla_cache_geometry_timing_trace_detail",
                "kv_transport_trace_detail",
            )),
            "Candidate geometry must use the trace-off run-local marker",
        )
        wrist = case.get("wrist_risk_policy")
        require(
            type(wrist) is dict and set(wrist) == set(WRIST_THRESHOLDS),
            "Candidate wrist risk settings must be predeclared",
        )
        for field, expected in (
            ("geometry_depth_tolerance_m", case.get("geometry_depth_tolerance_m")),
            *((f"wrist_risk_{key}", wrist[key]) for key in WRIST_THRESHOLDS),
        ):
            value = getattr(args, field, None)
            require(
                type(value) is float and type(expected) is float and math.isfinite(value)
                and value >= 0 and value == expected,
                f"Candidate numeric setting differs from declaration: {field}",
            )
        layer = case.get("kv_transport_start_layer")
        require(
            integer(layer) and type(getattr(args, "kv_transport_start_layer", None)) is int
            and args.kv_transport_start_layer == layer,
            "Candidate KV start layer must match the declaration",
        )
    require(
        Path(args.local_log_dir).resolve() == root / "logs",
        "Baseline logs must use the unique evidence root",
    )
    note = getattr(args, "run_id_note", None)
    require(
        note is None
        or (
            isinstance(note, str)
            and bool(note)
            and all(
                character.isascii() and (character.isalnum() or character in "_-.")
                for character in note
            )
        ),
        "Unsafe run-id note",
    )


def run_baseline_case(
    runner,
    upstream=None,
    args=None,
    *,
    enabled=False,
    case=None,
    evidence_root=None,
    expected_entry_sources=None,
    expected_query_sources=None,
    input_file_pins=None,
    initial_state_files=None,
    expected_states=None,
    expected_runtime_sources=None,
    loaded_runtime_sources=None,
    synchronize=None,
    clock=None,
    allow_georeuse=False,
    candidate_python_validator=None,
    observer_control=None,
):
    """Connect to runner.main without modifying the production evaluator.

    The caller owns import containment, device/deadline guards and runtime pin
    discovery. This function is CPU-tested integration, not GPU authorization.
    Disabled calls simply run the original entry with no inspection or files.
    """
    if not enabled:
        return runner.main()
    from analysis.stage1_baseline_timing_report import (
        require,
        strict_json,
        validate_fingerprint,
        validate_trace,
    )
    from georeuse.experiments.baseline_query_timing import install_baseline_query_timing

    require(
        callable(synchronize) and callable(loaded_runtime_sources),
        "Runtime pin reader and synchronizer required",
    )
    root = Path(evidence_root).resolve()
    require(
        any(
            root != allowed and root.is_relative_to(allowed)
            for allowed in (LOCAL_ROOT, REMOTE_ROOT)
        ),
        "Evidence must remain in the authorized GeoReuse project",
    )
    validate_options(args, case, root, allow_georeuse=allow_georeuse)
    georeuse = case["label"] == "georeuse"
    if observer_control is not None:
        from analysis.stage1_observer_control_capture import ObserverControlCapture

        require(
            type(observer_control) is ObserverControlCapture and case["label"] == "cache"
            and case["task_ids"] == [0] and case["num_trials_per_task"] == 1 and case["seed"] == 7
            and candidate_python_validator is not None,
            "Observer control requires the isolated faithful task-zero cache case",
        )
    require(
        candidate_python_validator is None or callable(candidate_python_validator),
        "Explicit callable Python verifier required",
    )
    candidate_hooks = None
    if georeuse:
        from analysis.stage1_matched_timing_report import validate_georeuse_trace

        validate_trace = validate_georeuse_trace
    if georeuse or candidate_python_validator is not None:
        from baselines.vla_cache.run_libero_subset_eval import CandidateHooks

        candidate_hooks = CandidateHooks(candidate_python_validator, georeuse=georeuse)
    require(not root.exists(), "Unique evidence root already exists")
    require(
        function_pins(runner.main, upstream.setup_logging, loaded_runtime_sources)
        == expected_entry_sources,
        "Entry callable sources changed",
    )
    for pins in (
        expected_entry_sources,
        expected_query_sources,
        input_file_pins,
        expected_runtime_sources,
    ):
        checked_pins(pins)
    checkpoint = Path(args.pretrained_checkpoint).resolve()
    checkpoint_files = {str(path.resolve()) for path in checkpoint.rglob("*") if path.is_file()}
    require(
        bool(checkpoint_files) and checkpoint_files <= set(input_file_pins),
        "Complete checkpoint file pins required",
    )
    require(
        isinstance(initial_state_files, dict)
        and set(initial_state_files) == {str(task) for task in case["task_ids"]},
        "Initial-state file roles required",
    )
    require(
        all(
            isinstance(path, str) and Path(path).is_absolute() and path in input_file_pins
            for path in initial_state_files.values()
        ),
        "Initial-state files must be content-pinned",
    )
    require(
        isinstance(expected_states, dict)
        and set(expected_states) == {str(task) for task in case["task_ids"]},
        "Independent state pins required",
    )
    for states in expected_states.values():
        require(
            isinstance(states, list) and len(states) == case["num_trials_per_task"],
            "State pin count mismatch",
        )
        for fingerprint in states:
            validate_fingerprint(fingerprint)
        require(
            len({json.dumps(fp, sort_keys=True) for fp in states}) == len(states),
            "Duplicate initial vectors",
        )
    original_setup = upstream.setup_logging
    require(
        not getattr(original_setup, "_georeuse_baseline_entry", False),
        "Baseline entry already installed",
    )
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    for name, value in (
        ("case.json", case),
        ("query-source-pins.json", expected_query_sources),
        ("state-pins.json", expected_states),
        (
            "manifest.json",
            {
                "entry_source_pins": expected_entry_sources,
                "runtime_source_pins": expected_runtime_sources,
                "input_file_pins": input_file_pins,
                "initial_state_files": initial_state_files,
                "scope": "baseline_entry_consistency_only",
                "stage1_exit_certified": False,
                "gpu_launch_authorized_by_this_entry": False,
            },
        ),
    ):
        write_json(root / name, value)
    errors, log_files = [], []
    controller = None
    summary_path = None
    started = False
    completed = False
    raised_type = None
    result = None
    timing_action = None
    sink = (root / "queries.jsonl").open("x")

    setup_hooks = (
        ["get_action", "get_libero_env", "save_rollout_video", "task_relevant_selection"]
        if georeuse else ["save_rollout_video"]
    )
    query_hooks = sorted([*setup_hooks, "predict_action"]) if georeuse else setup_hooks

    def verify_candidate_hooks():
        require(candidate_hooks.names == query_hooks, "Incomplete owned hook installation")
        candidate_hooks.verify(timing_action=timing_action)

    @functools.wraps(original_setup)
    def setup_logging(cfg):
        nonlocal controller, summary_path, started, timing_action
        require(not started, "Repeated evaluator setup")
        started = True
        for name, expected in (
            ("use_vla_cache", case["use_vla_cache"]),
            ("seed", case["seed"]),
            ("num_trials_per_task", case["num_trials_per_task"]),
            ("initial_states_path", "DEFAULT"),
            ("task_suite_name", "libero_spatial"),
            ("model_family", "openvla"),
            ("use_wandb", False),
        ):
            actual = getattr(cfg, name, None)
            require(
                type(actual) is type(expected) and actual == expected,
                f"Post-setup config mismatch: {name}",
            )
        require(
            Path(cfg.local_log_dir).resolve() == root / "logs",
            "Post-setup log path changed",
        )
        require(
            Path(cfg.pretrained_checkpoint).resolve() == checkpoint,
            "Post-setup checkpoint changed",
        )
        require(
            getattr(cfg, "run_id_note", None) == getattr(args, "run_id_note", None),
            "Run-id note changed",
        )
        if candidate_hooks is not None:
            require(
                candidate_hooks.names == setup_hooks,
                "Setup must verify the original model before wrapping prediction",
            )
            candidate_hooks.verify_before_prediction()
        runtime_sources = loaded_runtime_sources()
        require(
            runtime_sources == expected_runtime_sources,
            "Actual loaded runtime pins changed",
        )
        checked_pins(runtime_sources)
        write_json(root / "loaded-runtime-pins.json", runtime_sources)
        values = original_setup(cfg)
        log_file, local_path, run_id = values
        log_files.append(log_file)
        require(
            isinstance(run_id, str)
            and bool(run_id)
            and Path(run_id).name == run_id
            and run_id not in (".", ".."),
            "Unsafe evaluator run ID",
        )
        require(
            Path(local_path).resolve() == root / "logs" / (run_id + ".txt"),
            "Evaluator log path mismatch",
        )
        summary_path = root / "logs" / (run_id + "-subset-summary.json")
        options = {} if clock is None else {"clock": clock}
        if candidate_hooks is not None:
            candidate_hooks.verify()
            options["verify_hooks"] = verify_candidate_hooks
        if observer_control is not None:
            observer_control.install()
            if observer_control.mode == "off":
                return values
        controller = install_baseline_query_timing(
            upstream,
            enabled=True,
            sink=sink,
            synchronize=synchronize,
            label=case["label"],
            expected_sources=expected_query_sources,
            **options,
        )
        if candidate_hooks is not None:
            timing_action = upstream.get_action
        return values

    setup_logging._georeuse_baseline_entry = True
    try:
        upstream.setup_logging = setup_logging
        result = (
            runner.main(candidate_hooks=candidate_hooks)
            if candidate_hooks is not None else runner.main()
        )
        completed = result is None or (type(result) is int and result == 0)
        return result
    except BaseException as error:
        raised_type = type(error).__name__
        raise
    finally:
        if observer_control is not None:
            observer_control.close()
        if getattr(upstream, "setup_logging", None) is setup_logging:
            upstream.setup_logging = original_setup
        else:
            errors.append("Entry setup-hook ownership changed")
        if controller is not None:
            try:
                controller.close()
            except Exception as error:  # noqa: BLE001 - Preserve original evaluator exceptions.
                errors.append(f"Timing close failed: {type(error).__name__}")
        hook_names = None
        if candidate_hooks is not None:
            hook_names = candidate_hooks.names
            errors.extend(candidate_hooks.close())
        try:
            sink.close()
        except Exception as error:  # noqa: BLE001 - Independent status records diagnostic failures.
            errors.append(f"Trace close failed: {type(error).__name__}")
        for log_file in log_files:
            try:
                if log_file is not None and not log_file.closed:
                    log_file.close()
            except Exception as error:  # noqa: BLE001 - Do not replace the evaluator's original error.
                errors.append(f"Log close failed: {type(error).__name__}")
        report = None
        summary = None
        control_status = None
        if observer_control is not None:
            capture = observer_control.result()
            timing = controller.summary() if controller is not None else None
            valid_timing = (
                timing is None if observer_control.mode == "off" else
                timing is not None and timing["closed"] and timing["valid"]
                and timing["process_queries"] == len(capture["queries"])
            )
            if not (completed and capture["valid"] and valid_timing):
                errors.append("Incomplete live observer control evidence")
            if completed:
                try:
                    summary = strict_json(summary_path.read_bytes())
                    require(
                        summary["total_episodes"] == 1 and summary["task_ids"] == [0]
                        and summary["config"]["seed"] == 7
                        and summary["use_vla_cache"] is True
                        and summary["temporal_frame_protocol"] == "faithful-upstream"
                        and summary["georeuse_cache_mode"] == "off",
                        "Observer control evaluator summary differs",
                    )
                    capture["successes"] = summary["total_successes"]
                except Exception as error:  # Evidence failures do not change the policy result.
                    errors.append(f"Observer control summary failed: {type(error).__name__}: {error}")
            control_status = {**capture, "valid": not errors, "errors": list(errors),
                              "timing_observer_installed": controller is not None}
        elif controller is not None and completed and not errors:
            try:
                rows = [
                    strict_json(line) for line in (root / "queries.jsonl").read_text().splitlines()
                ]
                report = validate_trace(rows, case, expected_query_sources, expected_states)
                summary = strict_json(summary_path.read_bytes())
                for field, expected in (
                    ("task_ids", case["task_ids"]),
                    ("num_trials_per_task", case["num_trials_per_task"]),
                    ("use_vla_cache", case["use_vla_cache"]),
                    ("total_episodes", report["episode_records"]),
                    ("total_successes", report["successes"]),
                    ("temporal_frame_protocol", case["temporal_frame_protocol"]),
                    ("georeuse_cache_mode", case["georeuse_cache_mode"]),
                    ("task_suite_name", "libero_spatial"),
                ):
                    actual = summary.get(field)
                    require(
                        type(actual) is type(expected) and actual == expected,
                        f"Evaluator summary mismatch: {field}",
                    )
                summary_seed = summary.get("config", {}).get("seed")
                require(
                    type(summary_seed) is int and summary_seed == case["seed"],
                    "Summary seed mismatch",
                )
                require(
                    all(summary.get(name) is None for name in TRACE_OPTIONS),
                    "Summary diagnostic contamination",
                )
                require(
                    summary.get("decoder_private_replays") is None
                    and summary.get("vla_cache_geometry_timing_trace") is None
                    and summary.get("wrist_risk_policy")
                    == (case["wrist_risk_policy"] if georeuse else None)
                    and summary.get("defer_geometry_correspondence", False) is georeuse,
                    "Summary intervention contamination",
                )
                if georeuse:
                    require(
                        summary.get("geometry_depth_tolerance_m") == case["geometry_depth_tolerance_m"]
                        and summary.get("kv_transport_start_layer") == case["kv_transport_start_layer"],
                        "Candidate geometry or KV setting changed during evaluation",
                    )
                require(
                    summary.get("local_log_filepath")
                    == str(summary_path).removesuffix("-subset-summary.json") + ".txt",
                    "Summary log association mismatch",
                )
                require(
                    type(summary.get("success_rate")) is float
                    and summary["success_rate"] == report["successes"] / report["episode_records"],
                    "Summary success-rate mismatch",
                )
            except Exception as error:  # noqa: BLE001 - Invalid evidence must not alter completed policy results.
                errors.append(f"Evidence validation failed: {type(error).__name__}: {error}")
                report = None
        else:
            errors.append("Evaluation did not complete with an installed timing observer")
        status = {
            "evaluation_completed": completed,
            "raised_type": raised_type,
            "timing_installed": controller is not None,
            "evidence_valid": (report is not None or control_status is not None) and not errors,
            "errors": errors,
            "stage1_exit_certified": False,
            "observer_status": controller.summary() if controller is not None else None,
            "evaluator_summary_path": str(summary_path) if summary_path is not None else None,
        }
        if hook_names is not None:
            status["candidate_hook_bindings" if georeuse else "baseline_hook_bindings"] = hook_names
        try:
            if report is not None:
                write_json(root / "timing-report.json", report)
            if control_status is not None:
                write_json(root / "observer-control-capture.json", control_status)
            write_json(root / "entry-status.json", status)
        except (
            Exception
        ):  # Failure to persist is fatal, but never masks an existing policy exception.
            if raised_type is None:
                raise


if __name__ == "__main__":
    raise SystemExit(
        "This CPU-tested integration has no GPU launch CLI; "
        "use a separately validated guarded launcher."
    )
