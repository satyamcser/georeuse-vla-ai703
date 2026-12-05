#!/usr/bin/env python3
"""Run a small, task-subset LIBERO eval through upstream OpenVLA-OFT.

The upstream VLA-Cache runner always iterates over every task in a LIBERO
suite. For Stage 0 we need a reproducible smoke path that can run one or two
tasks first, then scale to the official full suite once the environment,
checkpoint, rendering stack, and cache mode are known-good.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from functools import wraps
from importlib import import_module
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"expected boolean value, got {value!r}")


def _parse_task_ids(value: str) -> list[int]:
    try:
        task_ids = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--task-ids must be a comma-separated list of integers"
        ) from exc
    if not task_ids:
        raise argparse.ArgumentTypeError("--task-ids must include at least one task id")
    if any(task_id < 0 for task_id in task_ids):
        raise argparse.ArgumentTypeError("--task-ids may not contain negative ids")
    return task_ids


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openvla-oft-dir", type=Path, required=True)
    parser.add_argument("--pretrained-checkpoint", type=Path, required=True)
    parser.add_argument("--task-suite-name", default="libero_spatial")
    parser.add_argument("--task-ids", type=_parse_task_ids, default="0")
    parser.add_argument("--num-trials-per-task", type=int, default=1)
    parser.add_argument("--use-vla-cache", type=_bool, default=False)
    parser.add_argument("--local-log-dir", type=Path, required=True)
    parser.add_argument("--run-id-note", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--env-img-res", type=int, default=256)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--num-open-loop-steps", type=int, default=8)
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--save-rollout-videos", action="store_true")
    parser.add_argument("--temporal-frame-protocol", choices=("faithful-upstream", "cache-epoch"),
                        default="faithful-upstream")
    parser.add_argument("--temporal-frame-trace", type=Path, default=None)
    parser.add_argument("--cache-slot-trace", type=Path, default=None)
    parser.add_argument("--vision-boundary-trace", type=Path, default=None)
    parser.add_argument("--decoder-boundary-trace", type=Path, default=None)
    parser.add_argument("--frame-coherence-trace", type=Path, default=None)
    parser.add_argument("--sensor-origin-trace", type=Path, default=None)
    parser.add_argument("--vla-cache-selection-trace", type=Path, default=None)
    parser.add_argument(
        "--vla-cache-selection-trace-detail",
        choices=("full", "none"),
        default="full",
        help=(
            "Write the VLA-Cache selection JSONL trace. Use 'none' for profiling "
            "runs that still need GeoReuse filtering but should avoid selection "
            "trace I/O."
        ),
    )
    parser.add_argument("--vla-cache-geometry-trace", type=Path, default=None)
    parser.add_argument(
        "--vla-cache-geometry-trace-detail",
        choices=("full", "summary", "none"),
        default="full",
        help=(
            "Geometry trace detail. 'summary' omits large per-token payloads; "
            "'none' computes geometry for decisions but skips geometry trace I/O."
        ),
    )
    parser.add_argument(
        "--vla-cache-geometry-timing-trace-detail",
        choices=("none", "summary"),
        default="none",
        help=(
            "Write per-query GeoReuse timing buckets next to the geometry trace. "
            "Use 'summary' for mixed-subset profiling runs."
        ),
    )
    parser.add_argument("--geometry-depth-tolerance-m", type=float, default=0.03)
    parser.add_argument("--defer-geometry-correspondence", action="store_true")
    parser.add_argument(
        "--kv-transport-trace-detail",
        choices=("full", "summary", "none"),
        default="full",
    )
    parser.add_argument(
        "--kv-transport-start-layer",
        type=int,
        default=0,
        help=(
            "First transformer layer whose cached K/V tensors should receive "
            "GeoReuse token transport. Use 2 for OpenVLA-OFT/VLA-Cache pruning-aware "
            "runs because layers before the first pruning layer recompute visual tokens."
        ),
    )
    parser.add_argument(
        "--georeuse-cache-mode",
        choices=(
            "off",
            "same-token-filter",
            "transport-target-filter",
            "transport-target-filter-wrist-fallback",
            "transport-target-filter-dynamic-wrist-risk",
            "kv-transport-target-filter",
            "kv-transport-inline-filter",
            "kv-transport-inline-filter-wrist-fallback",
            "kv-transport-inline-filter-dynamic-wrist-risk",
        ),
        default="off",
    )
    parser.add_argument("--wrist-risk-max-reuse-rate", type=float, default=0.60)
    parser.add_argument("--wrist-risk-max-transport-rate", type=float, default=0.60)
    parser.add_argument("--wrist-risk-max-collision-rate", type=float, default=0.20)
    parser.add_argument(
        "--wrist-risk-max-mean-pixel-displacement-px",
        type=float,
        default=64.0,
    )
    parser.add_argument(
        "--wrist-risk-min-valid-correspondence-rate",
        type=float,
        default=0.50,
    )
    args = parser.parse_args()
    if args.defer_geometry_correspondence and (
        not args.use_vla_cache
        or args.temporal_frame_protocol != "cache-epoch"
        or args.georeuse_cache_mode != "kv-transport-inline-filter-dynamic-wrist-risk"
        or args.vla_cache_geometry_trace is None
        or args.vla_cache_geometry_trace_detail != "none"
        or args.vla_cache_geometry_timing_trace_detail != "none"
        or args.kv_transport_trace_detail != "none"
        or (
            args.vla_cache_selection_trace is not None
            and args.vla_cache_selection_trace_detail != "none"
        )
        or args.frame_coherence_trace is not None
        or args.sensor_origin_trace is not None
    ):
        parser.error("Geometry deferral requires trace-off dynamic wrist-risk cache-epoch mode")
    return args


class CandidateHooks:
    """Own the video override and, for GeoReuse, the declared candidate hooks."""

    def __init__(self, verify_preinitialize=None, *, georeuse=True):
        self.georeuse = georeuse
        self._missing = object()
        self._bindings = {}
        self._functions = []
        self._verify_preinitialize = verify_preinitialize

    def replace(self, owner, name, function):
        key = (id(owner), name)
        current = vars(owner).get(name, self._missing)
        original = current
        if key in self._bindings:
            _, _, original, installed = self._bindings[key]
            if current is not installed:
                raise ValueError(f"Candidate hook ownership changed: {name}")
        setattr(owner, name, function)
        self._bindings[key] = (owner, name, original, function)
        self._functions.append((key, function, function.__code__, vars(function).get("__wrapped__")))

    @property
    def names(self):
        return sorted(name for _, name, _, _ in self._bindings.values())

    def _changed_functions(self):
        return {
            key for key, function, code, predecessor in self._functions
            if function.__code__ is not code or vars(function).get("__wrapped__") is not predecessor
        }

    def verify(self, *, timing_action=None):
        for owner, name, _, installed in self._bindings.values():
            current = vars(owner).get(name, self._missing)
            if timing_action is not None and name == "get_action":
                if current is timing_action and vars(timing_action).get("__wrapped__") is installed:
                    continue
            elif current is installed:
                continue
            raise ValueError(f"Candidate hook ownership changed: {name}")
        changed = self._changed_functions()
        if changed:
            name = min(name for _, name in changed)
            raise ValueError(f"Candidate hook code/link changed: {name}")

    def verify_before_prediction(self):
        self.verify()
        if self._verify_preinitialize is not None:
            self._verify_preinitialize(self)

    def source_bound_wrappers(self, upstream, openvla_utils, witness):
        """Bind pre-initialization hooks to originals and factories in the Python book."""
        from georeuse.experiments.baseline_python_reference import PythonReferenceWitness

        if type(witness) is not PythonReferenceWitness or witness.closed or not witness.valid:
            raise ValueError("Live independent Python witness required for candidate hooks")
        self.verify()
        expected = {
            (id(upstream), "save_rollout_video"): (("video_installer", "skip_rollout_video"),),
        }
        if self.georeuse:
            expected.update({
                (id(upstream), "get_action"): (
                    ("geometry_installer", "traced_get_action"),
                    ("temporal_action_factory", "wrapped"),
                ),
                (id(upstream), "get_libero_env"): (("geometry_installer", "traced_get_libero_env"),),
                (id(openvla_utils), "task_relevant_selection"): (
                    ("selection_installer", "traced_task_relevant_selection"),
                ),
            })
        if set(self._bindings) != set(expected):
            raise ValueError("Candidate pre-initialize hook slots differ")
        wrappers = []
        for key, factories in expected.items():
            _, name, original, installed = self._bindings[key]
            if original is not witness.endpoints.get(name):
                raise ValueError(f"Candidate original differs from Python declaration: {name}")
            predecessor = original
            records = [row for row in self._functions if row[0] == key]
            if len(records) != len(factories):
                raise ValueError(f"Candidate hook depth differs: {name}")
            for (_, function, code, wrapped), (role, code_name) in zip(records, factories, strict=True):
                factory = witness.endpoints.get(role)
                if (
                    factory is None
                    or function.__globals__ is not factory.__globals__
                    or not any(
                        item is code and code.co_name == code_name
                        for item in factory.__code__.co_consts
                    )
                    or wrapped is not predecessor
                ):
                    raise ValueError(f"Candidate hook factory/predecessor differs: {name}")
                predecessor = function
                wrappers.append(function)
            if installed is not predecessor:
                raise ValueError(f"Candidate hook terminal binding differs: {name}")
        return tuple(wrappers)

    def close(self):
        errors = []
        changed = self._changed_functions()
        for key, (owner, name, original, installed) in reversed(self._bindings.items()):
            if vars(owner).get(name, self._missing) is not installed:
                errors.append(f"Candidate hook ownership changed: {name}")
                continue
            if key in changed:
                errors.append(f"Candidate hook code/link changed: {name}")
                continue
            try:
                if original is self._missing:
                    delattr(owner, name)
                else:
                    setattr(owner, name, original)
            except Exception as error:  # noqa: BLE001 - Continue restoring independent slots.
                errors.append(f"Candidate hook restore failed: {name} ({type(error).__name__})")
                continue
            if vars(owner).get(name, self._missing) is not original:
                errors.append(f"Candidate hook original binding was not restored: {name}")
        self._bindings.clear()
        self._functions.clear()
        return errors


def main(*, candidate_hooks: CandidateHooks | None = None) -> int:
    args = parse_args()
    defer_geometry = getattr(args, "defer_geometry_correspondence", False)
    if candidate_hooks is not None:
        if candidate_hooks.georeuse and (
            not defer_geometry or args.georeuse_cache_mode != "kv-transport-inline-filter-dynamic-wrist-risk"
            or args.temporal_frame_protocol != "cache-epoch" or not args.use_vla_cache
        ):
            raise ValueError("Candidate hooks require the trace-off cache-epoch geometry condition")
        if not candidate_hooks.georeuse and (
            defer_geometry or args.georeuse_cache_mode != "off"
            or args.temporal_frame_protocol != "faithful-upstream"
        ):
            raise ValueError("Baseline hooks require the faithful upstream condition")
    replace_hook = setattr if candidate_hooks is None else candidate_hooks.replace
    _validate_frame_coherence_args(args)
    _validate_sensor_origin_args(args)
    _validate_decoder_boundary_args(args)
    if args.vision_boundary_trace is not None and args.cache_slot_trace is None:
        raise ValueError("Vision boundary trace requires cache-slot trace")
    if args.cache_slot_trace is not None and (
        not args.use_vla_cache or args.temporal_frame_protocol != "cache-epoch"
        or args.georeuse_cache_mode != "off"
    ):
        raise ValueError("Cache-slot tracing requires official VLA-Cache/cache-epoch")
    openvla_dir = args.openvla_oft_dir.resolve()
    checkpoint = args.pretrained_checkpoint.resolve()
    log_dir = args.local_log_dir.resolve()

    if not openvla_dir.exists():
        raise FileNotFoundError(f"missing OpenVLA-OFT directory: {openvla_dir}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"missing checkpoint directory: {checkpoint}")

    os.chdir(openvla_dir)
    sys.path.insert(0, str(openvla_dir))

    upstream = _import_upstream(args)
    geometry_tracer = None
    if args.vla_cache_geometry_trace is not None:
        geometry_tracer = _install_same_frame_geometry_trace(
            upstream,
            trace_path=args.vla_cache_geometry_trace,
            depth_tolerance_m=args.geometry_depth_tolerance_m,
            kv_trace_detail=args.kv_transport_trace_detail,
            geometry_trace_detail=args.vla_cache_geometry_trace_detail,
            timing_trace_detail=args.vla_cache_geometry_timing_trace_detail,
            defer_correspondence=defer_geometry,
            replace_hook=replace_hook,
        )
    wrist_risk_policy = _build_wrist_risk_policy(args)
    if geometry_tracer is not None and args.georeuse_cache_mode == "kv-transport-target-filter":
        _install_kv_cache_transport(
            upstream,
            geometry_tracer,
            start_layer_idx=args.kv_transport_start_layer,
        )
    token_filter = _build_georeuse_token_filter(
        geometry_tracer,
        args.georeuse_cache_mode,
        wrist_risk_policy,
    )
    if (
        args.vla_cache_selection_trace is not None
        or geometry_tracer is not None
        or token_filter is not None
    ):
        _install_vla_cache_selection_trace(
            args.vla_cache_selection_trace,
            on_selection=geometry_tracer.on_selection if geometry_tracer is not None else None,
            token_filter=token_filter,
            write_trace=(
                args.vla_cache_selection_trace is not None
                and args.vla_cache_selection_trace_detail == "full"
            ),
            replace_hook=replace_hook,
        )

    if not args.save_rollout_videos:
        _install_skip_rollout_video(upstream, replace_hook=replace_hook)

    if args.temporal_frame_protocol == "cache-epoch" and not args.use_vla_cache:
        raise ValueError("Cache-epoch temporal control requires VLA-Cache")
    from georeuse.experiments.temporal_frame_protocol import install_temporal_frame_protocol

    install_temporal_frame_protocol(
        upstream, import_module("experiments.robot.openvla_utils"),
        protocol=args.temporal_frame_protocol, trace_path=args.temporal_frame_trace,
        replace_action=replace_hook,
    )

    cfg = upstream.GenerateConfig(
        use_vla_cache=args.use_vla_cache,
        pretrained_checkpoint=checkpoint,
        task_suite_name=args.task_suite_name,
        num_trials_per_task=args.num_trials_per_task,
        num_steps_wait=args.num_steps_wait,
        env_img_res=args.env_img_res,
        local_log_dir=str(log_dir),
        use_wandb=False,
        seed=args.seed,
        num_open_loop_steps=args.num_open_loop_steps,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        run_id_note=args.run_id_note,
    )

    upstream.validate_config(cfg)
    upstream.set_seed_everywhere(cfg.seed)
    if candidate_hooks is not None:
        candidate_hooks.verify_before_prediction()
    (
        model,
        action_head,
        proprio_projector,
        noisy_action_projector,
        processor,
    ) = upstream.initialize_model(cfg)
    inline_transport = geometry_tracer is not None and args.georeuse_cache_mode in {
        "kv-transport-inline-filter",
        "kv-transport-inline-filter-dynamic-wrist-risk",
    }
    if inline_transport and candidate_hooks is None:
        _install_inline_kv_cache_transport(
            model,
            geometry_tracer,
            start_layer_idx=args.kv_transport_start_layer,
        )
    resize_size = upstream.get_image_resize_size(cfg)
    log_file, local_log_filepath, run_id = upstream.setup_logging(cfg)
    if inline_transport and candidate_hooks is not None:
        # Setup logging reads the original initialized objects. The matched
        # entry owns cleanup before its final read of those same objects.
        _install_inline_kv_cache_transport(
            model,
            geometry_tracer,
            start_layer_idx=args.kv_transport_start_layer,
            replace_hook=replace_hook,
        )

    benchmark_dict = upstream.benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    invalid_task_ids = [task_id for task_id in args.task_ids if task_id >= task_suite.n_tasks]
    if invalid_task_ids:
        raise ValueError(
            f"invalid task ids {invalid_task_ids}; "
            f"{cfg.task_suite_name} has {task_suite.n_tasks} tasks"
        )

    total_episodes, total_successes = 0, 0
    slot_controller = None
    coherence_controller = None
    sensor_controller = None
    try:
        if args.cache_slot_trace is not None:
            from georeuse.experiments.cache_slot_trace import install_cache_slot_trace

            slot_controller = install_cache_slot_trace(
                upstream, model, trace_path=args.cache_slot_trace,
                protocol=args.temporal_frame_protocol, cache_mode=args.georeuse_cache_mode,
                use_vla_cache=args.use_vla_cache,
                boundary_trace_path=args.vision_boundary_trace,
                decoder_trace_path=args.decoder_boundary_trace,
            )
        sensor_controller = _install_sensor_origin_trace(upstream, args.sensor_origin_trace)
        coherence_controller = _install_frame_coherence_trace(
            upstream, geometry_tracer, args.frame_coherence_trace,
            sensor_origin_reader=(
                sensor_controller.origins if sensor_controller is not None else None
            ),
            metric_depth_observer=(
                sensor_controller.record_metric_depth if sensor_controller is not None else None
            ),
        )
        upstream.log_message(f"Task suite: {cfg.task_suite_name}", log_file)
        upstream.log_message(f"Subset task ids: {args.task_ids}", log_file)
        upstream.log_message(f"Use VLA-Cache: {cfg.use_vla_cache}", log_file)
        for task_id in args.task_ids:
            total_episodes, total_successes = upstream.run_task(
                cfg,
                task_suite,
                task_id,
                model,
                resize_size,
                processor,
                action_head,
                proprio_projector,
                noisy_action_projector,
                total_episodes,
                total_successes,
                log_file,
            )
    finally:
        try:
            if coherence_controller is not None:
                geometry_tracer.geometry_capture_observer = None
                geometry_tracer.metric_depth_observer = None
                coherence_controller.close()
        finally:
            try:
                if slot_controller is not None:
                    slot_controller.close()
            finally:
                try:
                    if sensor_controller is not None:
                        sensor_controller.close()
                finally:
                    if log_file:
                        log_file.close()

    decoder_replays = None
    if slot_controller is not None and slot_controller.decoder_capture is not None:
        # This point is reached only after all live query/sensor/cache hooks close.
        decoder_replays = slot_controller.decoder_capture.save_replays()
    final_success_rate = float(total_successes) / float(total_episodes) if total_episodes else 0.0
    summary = {
        "run_id": run_id,
        "local_log_filepath": local_log_filepath,
        "task_suite_name": cfg.task_suite_name,
        "task_ids": args.task_ids,
        "num_trials_per_task": cfg.num_trials_per_task,
        "use_vla_cache": cfg.use_vla_cache,
        "defer_geometry_correspondence": defer_geometry,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "success_rate": final_success_rate,
        "config": _jsonable(asdict(cfg)),
        "vla_cache_selection_trace": (
            str(args.vla_cache_selection_trace.resolve())
            if args.vla_cache_selection_trace is not None
            and args.vla_cache_selection_trace_detail == "full"
            else None
        ),
        "vla_cache_selection_trace_detail": args.vla_cache_selection_trace_detail,
        "vla_cache_geometry_trace": (
            str(args.vla_cache_geometry_trace.resolve())
            if args.vla_cache_geometry_trace is not None
            and args.vla_cache_geometry_trace_detail != "none"
            else None
        ),
        "vla_cache_geometry_trace_detail": args.vla_cache_geometry_trace_detail,
        "vla_cache_geometry_timing_trace": (
            str(
                args.vla_cache_geometry_trace.resolve().parent
                / "vla_cache_geometry_timing_trace.jsonl"
            )
            if args.vla_cache_geometry_trace is not None
            and args.vla_cache_geometry_timing_trace_detail != "none"
            else None
        ),
        "vla_cache_geometry_timing_trace_detail": (
            args.vla_cache_geometry_timing_trace_detail
        ),
        "georeuse_cache_mode": args.georeuse_cache_mode,
        "temporal_frame_protocol": args.temporal_frame_protocol,
        "cache_slot_trace": (str(args.cache_slot_trace.resolve())
                             if args.cache_slot_trace is not None else None),
        "vision_boundary_trace": (str(args.vision_boundary_trace.resolve())
                                  if args.vision_boundary_trace is not None else None),
        "decoder_boundary_trace": (str(args.decoder_boundary_trace.resolve())
                                   if args.decoder_boundary_trace is not None else None),
        "decoder_private_replays": decoder_replays,
        "frame_coherence_trace": (str(args.frame_coherence_trace.resolve())
                                  if args.frame_coherence_trace is not None else None),
        "sensor_origin_trace": (str(args.sensor_origin_trace.resolve())
                                if args.sensor_origin_trace is not None else None),
        "temporal_frame_trace": (str(args.temporal_frame_trace.resolve())
                                 if args.temporal_frame_trace is not None else None),
        "wrist_risk_policy": (
            asdict(wrist_risk_policy.config) if wrist_risk_policy is not None else None
        ),
    }
    if defer_geometry:
        summary.update(
            geometry_depth_tolerance_m=args.geometry_depth_tolerance_m,
            kv_transport_start_layer=args.kv_transport_start_layer,
        )
    summary_path = log_dir / f"{run_id}-subset-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _validate_decoder_boundary_args(args):
    if args.decoder_boundary_trace is None:
        return
    if args.cache_slot_trace is None:
        raise ValueError("Decoder boundary trace requires cache-slot trace")
    if (not args.use_vla_cache or args.temporal_frame_protocol != "cache-epoch"
            or args.georeuse_cache_mode != "off"):
        raise ValueError("Decoder boundary trace requires official VLA-Cache/cache-epoch")


def _validate_frame_coherence_args(args):
    if args.frame_coherence_trace is None:
        return
    if (not args.use_vla_cache or args.temporal_frame_protocol != "cache-epoch"
            or args.georeuse_cache_mode != "off" or args.vla_cache_geometry_trace is None):
        raise ValueError(
            "Frame coherence requires official/cache-epoch and existing geometry capture"
        )


def _import_upstream(args):
    if args.frame_coherence_trace is None:
        return import_module("experiments.robot.libero.run_libero_eval")
    from georeuse.experiments.contained_import_logging import (
        contained_robosuite_logging,
        validate_loaded_robosuite_logger,
    )

    root = args.local_log_dir.resolve()
    validate_loaded_robosuite_logger(root)
    with contained_robosuite_logging(root):
        upstream = import_module("experiments.robot.libero.run_libero_eval")
    validate_loaded_robosuite_logger(root)
    if all(getattr(args, name, None) is not None for name in (
        "vision_boundary_trace", "sensor_origin_trace",
    )):
        from georeuse.experiments.joint_capture_device import guard_joint_capture_device

        guard_joint_capture_device(args)
    return upstream


def _validate_sensor_origin_args(args):
    if args.sensor_origin_trace is None:
        return
    if args.frame_coherence_trace is None:
        raise ValueError("Sensor-origin tracing requires the existing frame-coherence trace")


def _install_sensor_origin_trace(upstream, path):
    if path is None:
        return None
    from georeuse.experiments.sensor_origin_trace import install_sensor_origin_trace

    return install_sensor_origin_trace(upstream, path)


def _install_frame_coherence_trace(
    upstream, geometry_tracer, path, *, sensor_origin_reader=None, metric_depth_observer=None,
):
    if path is None:
        return None
    from georeuse.experiments.frame_coherence_capture import (
        install_frame_coherence_capture,
        passive_geometry_runtime_facts,
        pin_frame_sources,
    )

    if geometry_tracer is None or geometry_tracer.geometry_capture_observer is not None:
        raise ValueError("An unoccupied existing geometry capture observer is required")
    if getattr(geometry_tracer, "metric_depth_observer", None) is not None:
        raise ValueError("An unoccupied metric depth observer is required")
    capture = install_frame_coherence_capture(
        upstream, path=path, loaded_sources=pin_frame_sources(upstream),
        preparation_facts=lambda: passive_geometry_runtime_facts(geometry_tracer._env),
        sensor_origin_reader=sensor_origin_reader,
    )

    def observe(captured, env, query):
        capture.record_geometry(captured, runtime_facts=passive_geometry_runtime_facts(env),
                                geometry_query=query)

    geometry_tracer.geometry_capture_observer = observe
    geometry_tracer.metric_depth_observer = metric_depth_observer
    return capture


def _install_skip_rollout_video(upstream, *, replace_hook=setattr):
    @wraps(upstream.save_rollout_video)
    def skip_rollout_video(
        rollout_images,
        idx,
        success,
        task_description,
        log_file=None,
        view="primary",
    ):
        message = f"Skipped rollout video for episode={idx}, view={view}, success={success}"
        print(message)
        if log_file is not None:
            log_file.write(message + "\n")
        return None

    replace_hook(upstream, "save_rollout_video", skip_rollout_video)


def _install_vla_cache_selection_trace(
    trace_path: Path | None,
    *,
    on_selection: Callable[[object], None] | None = None,
    token_filter: Callable[[object], list[int] | None] | None = None,
    write_trace: bool = True,
    replace_hook=setattr,
) -> None:
    """Trace upstream task_relevant_selection without changing its returned values."""

    from georeuse.experiments.vla_cache_attention_probe import (
        JsonlSelectionTraceWriter,
        summarize_task_relevant_selection,
    )

    openvla_utils = import_module("experiments.robot.openvla_utils")
    vla_cache_utils = import_module("experiments.robot.vla_cache_utils")
    writer = JsonlSelectionTraceWriter(trace_path) if write_trace and trace_path else None

    @wraps(openvla_utils.task_relevant_selection)
    def traced_task_relevant_selection(
        multihead_attention,
        image,
        significant_patches,
        primary=True,
        top_k=100,
    ):
        attn_score = vla_cache_utils.token_attention_merge(
            multihead_attention,
            primary=primary,
        )
        top_patches = vla_cache_utils.get_top_attention_patches(attn_score, top_k)
        token_offset = 1 if primary else 257
        top_patch_set = {int(patch_id) for patch_id in top_patches}
        remaining = sorted(
            int(patch_id) + token_offset
            for patch_id in significant_patches
            if int(patch_id) not in top_patch_set
        )
        if writer is not None:
            summary = writer.append(
                stream="primary" if primary else "wrist",
                static_patch_ids=significant_patches,
                top_attention_patch_ids=top_patches,
                token_offset=token_offset,
                extra={
                    "remaining_from_upstream": [int(token) for token in remaining],
                    "top_k": int(top_k),
                },
            )
        else:
            summary = summarize_task_relevant_selection(
                stream="primary" if primary else "wrist",
                static_patch_ids=significant_patches,
                top_attention_patch_ids=top_patches,
                token_offset=token_offset,
            )
        if on_selection is not None:
            on_selection(summary)
        if token_filter is not None:
            filtered = token_filter(summary)
            if filtered is not None:
                remaining = filtered
        return image, remaining

    replace_hook(openvla_utils, "task_relevant_selection", traced_task_relevant_selection)


def _build_georeuse_token_filter(
    geometry_tracer: Any | None,
    cache_mode: str,
    wrist_risk_policy: Any | None,
) -> Callable[[object], list[int] | None] | None:
    if geometry_tracer is None:
        return None
    if cache_mode == "same-token-filter":
        return geometry_tracer.same_token_filtered_token_ids
    if cache_mode in {
        "transport-target-filter",
        "kv-transport-target-filter",
    }:
        return geometry_tracer.transport_target_filtered_token_ids
    if cache_mode == "transport-target-filter-wrist-fallback":
        return _primary_only_filter(geometry_tracer.transport_target_filtered_token_ids)
    if cache_mode == "transport-target-filter-dynamic-wrist-risk":
        if wrist_risk_policy is None:
            return geometry_tracer.transport_target_filtered_token_ids
        return lambda summary: geometry_tracer.risk_aware_transport_target_filtered_token_ids(
            summary,
            wrist_risk_policy,
        )
    if cache_mode == "kv-transport-inline-filter":
        return geometry_tracer.kv_transport_target_filtered_token_ids
    if cache_mode == "kv-transport-inline-filter-wrist-fallback":
        return _primary_only_filter(geometry_tracer.kv_transport_target_filtered_token_ids)
    if cache_mode == "kv-transport-inline-filter-dynamic-wrist-risk":
        if wrist_risk_policy is None:
            return geometry_tracer.kv_transport_target_filtered_token_ids
        return lambda summary: geometry_tracer.risk_aware_kv_transport_target_filtered_token_ids(
            summary,
            wrist_risk_policy,
        )
    return None


def _build_wrist_risk_policy(args: argparse.Namespace) -> Any | None:
    if args.georeuse_cache_mode not in {
        "transport-target-filter-dynamic-wrist-risk",
        "kv-transport-inline-filter-dynamic-wrist-risk",
    }:
        return None
    from georeuse.policy import WristRiskConfig, WristRiskPolicy

    return WristRiskPolicy(
        WristRiskConfig(
            max_reuse_rate=args.wrist_risk_max_reuse_rate,
            max_transport_rate=args.wrist_risk_max_transport_rate,
            max_collision_rate=args.wrist_risk_max_collision_rate,
            max_mean_pixel_displacement_px=args.wrist_risk_max_mean_pixel_displacement_px,
            min_valid_correspondence_rate=args.wrist_risk_min_valid_correspondence_rate,
        )
    )


def _primary_only_filter(
    filter_fn: Callable[[object], list[int] | None],
) -> Callable[[object], list[int] | None]:
    """Apply a GeoReuse token filter only to primary-camera selections.

    Returning ``None`` for the wrist stream intentionally preserves upstream
    VLA-Cache behavior there. This is a diagnostic safety fallback for cases
    where wrist geometry filtering is suspected to remove useful cache state.
    """

    def wrapped(selection_summary: object) -> list[int] | None:
        summary = (
            selection_summary
            if isinstance(selection_summary, dict)
            else asdict(selection_summary)
        )
        if str(summary["stream"]) != "primary":
            return None
        return filter_fn(selection_summary)

    return wrapped


def _install_same_frame_geometry_trace(
    upstream,
    *,
    trace_path: Path,
    depth_tolerance_m: float,
    kv_trace_detail: str,
    geometry_trace_detail: str,
    timing_trace_detail: str,
    defer_correspondence: bool = False,
    replace_hook=setattr,
):
    """Capture same-rollout RGB-D correspondences at cached-query points."""

    from georeuse.experiments.vla_cache_rollout_geometry import SameFrameGeometryTracer

    tracer = SameFrameGeometryTracer(
        trace_path=trace_path,
        depth_tolerance_m=depth_tolerance_m,
        kv_trace_full_moves=kv_trace_detail == "full",
        kv_trace_enabled=kv_trace_detail != "none",
        geometry_trace_detail=geometry_trace_detail,
        timing_trace_detail=timing_trace_detail,
        defer_correspondence=defer_correspondence,
    )
    original_get_action = upstream.get_action

    @wraps(upstream.get_libero_env)
    def traced_get_libero_env(task, model_family, resolution=256):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        task_description = task.language
        task_bddl_file = os.path.join(
            get_libero_path("bddl_files"),
            task.problem_folder,
            task.bddl_file,
        )
        env = OffScreenRenderEnv(
            bddl_file_name=task_bddl_file,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=resolution,
            camera_widths=resolution,
            camera_depths=True,
        )
        env.seed(0)
        tracer.set_env(env, camera_height=resolution, camera_width=resolution)
        return env, task_description

    @wraps(original_get_action)
    def traced_get_action(*args, **kwargs):
        try:
            tracer.before_get_action(
                reset_history=defer_correspondence and kwargs.get("last_caches") is None,
            )
            action_started = time.perf_counter()
            result = original_get_action(*args, **kwargs)
        except BaseException:
            if defer_correspondence:
                tracer.abort_deferred_query()
            raise
        tracer.record_model_action_ms((time.perf_counter() - action_started) * 1000.0)
        tracer.after_get_action()
        return result

    replace_hook(upstream, "get_libero_env", traced_get_libero_env)
    replace_hook(upstream, "get_action", traced_get_action)
    return tracer


def _install_kv_cache_transport(upstream, geometry_tracer, *, start_layer_idx: int) -> None:
    """Move previous-frame KV states before upstream VLA-Cache pruning uses them."""

    from georeuse.cache import apply_dynamic_cache_token_transport
    from georeuse.experiments.vla_cache_attention_probe import (
        summarize_task_relevant_selection,
    )

    openvla_utils = import_module("experiments.robot.openvla_utils")
    robot_utils = import_module("experiments.robot.robot_utils")
    vla_cache_utils = import_module("experiments.robot.vla_cache_utils")
    original_get_vla_action = robot_utils.get_vla_action

    def georeuse_get_vla_action(*args, **kwargs):
        cfg = kwargs.get("cfg")
        obs = kwargs.get("obs")
        last_caches = kwargs.get("last_caches")
        if cfg is not None and obs is not None and last_caches is not None and cfg.use_vla_cache:
            _transport_prompt_cache_for_observation(
                cfg=cfg,
                obs=obs,
                last_caches=last_caches,
                geometry_tracer=geometry_tracer,
                openvla_utils=openvla_utils,
                vla_cache_utils=vla_cache_utils,
                summarize_task_relevant_selection=summarize_task_relevant_selection,
                apply_dynamic_cache_token_transport=apply_dynamic_cache_token_transport,
                start_layer_idx=start_layer_idx,
            )
        return original_get_vla_action(*args, **kwargs)

    robot_utils.get_vla_action = georeuse_get_vla_action
    upstream.get_action.__globals__["get_vla_action"] = georeuse_get_vla_action


def _install_inline_kv_cache_transport(
    model,
    geometry_tracer,
    *,
    start_layer_idx: int,
    replace_hook=setattr,
) -> None:
    """Apply staged KV moves at the model boundary without duplicate selection."""

    from georeuse.cache import apply_dynamic_cache_token_transport

    original_predict_action = model.predict_action

    def georeuse_predict_action(*args, **kwargs):
        past_key_values = kwargs.get("past_key_values")
        moves = geometry_tracer.drain_pending_kv_moves()
        if moves:
            transport_summary = apply_dynamic_cache_token_transport(
                past_key_values,
                moves,
                start_layer_idx=start_layer_idx,
            )
            geometry_tracer.write_kv_transport_record(
                moves=moves,
                transport_summary=transport_summary,
            )
        return original_predict_action(*args, **kwargs)

    replace_hook(model, "predict_action", georeuse_predict_action)


def _transport_prompt_cache_for_observation(
    *,
    cfg,
    obs,
    last_caches,
    geometry_tracer,
    openvla_utils,
    vla_cache_utils,
    summarize_task_relevant_selection,
    apply_dynamic_cache_token_transport,
    start_layer_idx: int,
) -> None:
    prompt_cache = last_caches.get("past_key_values")
    prev_attn = last_caches.get("attentions")
    if prompt_cache is None or prev_attn is None:
        return
    all_images = [obs["full_image"]]
    if cfg.num_images_in_input > 1:
        all_images.extend([obs[key] for key in obs.keys() if "wrist" in key])
    if len(all_images) < 2 or "prev_images" not in obs:
        return
    current_images = openvla_utils.prepare_images_for_vla(all_images, cfg)
    previous_images = openvla_utils.prepare_images_for_vla(obs["prev_images"], cfg)
    stream_specs = (
        ("primary", True, 1, current_images[0], previous_images[0]),
        ("wrist", False, 257, current_images[1], previous_images[1]),
    )
    moves = []
    for stream, primary, token_offset, current_image, previous_image in stream_specs:
        static_patches = vla_cache_utils.find_static_patches(
            current_image,
            previous_image,
            top_k=150,
        )
        attn_score = vla_cache_utils.token_attention_merge(prev_attn, primary=primary)
        top_patches = vla_cache_utils.get_top_attention_patches(attn_score, top_k=100)
        summary = summarize_task_relevant_selection(
            stream=stream,
            static_patch_ids=static_patches,
            top_attention_patch_ids=top_patches,
            token_offset=token_offset,
        )
        moves.extend(geometry_tracer.kv_transport_token_moves(summary))
    transport_summary = apply_dynamic_cache_token_transport(
        prompt_cache,
        moves,
        start_layer_idx=start_layer_idx,
    )
    geometry_tracer.write_kv_transport_record(
        moves=moves,
        transport_summary=transport_summary,
    )


if __name__ == "__main__":
    raise SystemExit(main())
