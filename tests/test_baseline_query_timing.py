import __future__

import ast
import contextlib
import functools
import hashlib
import io
import json
import random
import struct
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from baselines.vla_cache import run_libero_subset_eval
from georeuse.experiments.baseline_query_timing import (
    install_baseline_query_timing,
    loaded_function_pins,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = "b265b241a608138ce09a4426312fe6eb32a6327af2c1b45377677c6723ec1cf8"


class State:
    def __init__(self, *values):
        self.values = values
        self.shape = (len(values),)
        self.dtype = "float64"

    def tobytes(self, order="C"):
        return struct.pack("d" * len(self.values), *self.values)


def source_path():
    choices = (
        ROOT / "artifacts/remote/pinned_run_libero_eval_temporal_audit_20261003.py",
        Path("/rhome/satyam/projects/georeuse-vla/third_party/")
        / "vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/experiments/robot/libero/run_libero_eval.py",
    )
    for path in choices:
        if (
            path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA
        ):
            return path
    raise ValueError("Exact pinned evaluator source required for CPU contract")


def fixture(cache=False, *, duplicate=False, action_error=None):
    upstream = ModuleType("baseline_timing_fixture")
    cfg = SimpleNamespace(
        use_vla_cache=cache,
        seed=7,
        num_trials_per_task=2,
        initial_states_path="DEFAULT",
        model_family="openvla",
        env_img_res=256,
        use_wandb=False,
    )
    states = [State(1, 2), State(3, 4)]
    if duplicate:
        states[1] = states[0]
    counters = {"reset": 0, "set_init": 0, "actions": 0}
    results = []
    custom_rng = random.Random(703)

    def load_initial_states(cfg, task_suite, task_id, log_file=None):
        return states, None

    def get_action(cfg, model=None, observation=None, task_description=None, **kwargs):
        counters["actions"] += 1
        if action_error is not None:
            raise action_error
        result = (
            observation,
            object() if cfg.use_vla_cache else None,
            random.random(),
            custom_rng.random(),
        )
        results.append(result)
        return result

    def run_episode(
        cfg,
        env,
        task_description,
        model,
        resize_size,
        processor=None,
        action_head=None,
        proprio_projector=None,
        noisy_action_projector=None,
        initial_state=None,
        log_file=None,
    ):
        counters["reset"] += 1
        counters["set_init"] += 1
        for _ in range(2):
            upstream.get_action(cfg, model, initial_state, task_description)
        return (
            initial_state.values[0] == 1,
            [],
            [],
            {
                "episode_time": 0.002,
                "episode_step": 2,
                "episode_task_static_tokens_primary": 0,
                "episode_task_static_tokens_wrist": 0,
            },
        )

    upstream.load_initial_states = load_initial_states
    upstream.get_action = get_action
    upstream.run_episode = run_episode
    upstream.get_libero_env = lambda *a, **k: (object(), "fake task")
    upstream.log_message = lambda *a, **k: None
    upstream.save_rollout_video = lambda *a, **k: None
    upstream.tqdm = SimpleNamespace(tqdm=lambda rows: rows)
    path = source_path()
    node = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "run_task"
    )
    exec(  # noqa: S102 - Only the SHA-verified pinned run_task AST is executed.
        compile(
            ast.Module(body=[node], type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        upstream.__dict__,
    )
    suite = SimpleNamespace(get_task=lambda task_id: object())
    return upstream, cfg, suite, states, counters, results, custom_rng


def run_task(upstream, cfg, suite, task=0):
    with contextlib.redirect_stdout(io.StringIO()):
        return upstream.run_task(cfg, suite, task, object(), 224)


def install(
    upstream, *, label="full-inference", sink=None, synchronize=None, clock=None
):
    sink = io.StringIO() if sink is None else sink
    ticks = iter(range(0, 100_000_000, 1_000_000))
    controller = install_baseline_query_timing(
        upstream,
        enabled=True,
        sink=sink,
        synchronize=synchronize or (lambda: None),
        label=label,
        expected_sources=loaded_function_pins(upstream),
        clock=clock or (lambda: next(ticks)),
    )
    return controller, sink


class BaselineQueryTimingTests(unittest.TestCase):
    def test_default_disabled_is_true_noop(self):
        upstream = object()
        self.assertIsNone(install_baseline_query_timing(upstream))

    def test_actual_run_task_state_association_and_no_cache_episodes(self):
        upstream, cfg, suite, states, counters, results, _ = fixture()
        controller, sink = install(upstream)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        rows = [json.loads(line) for line in sink.getvalue().splitlines()]
        queries = [r for r in rows if r["kind"] == "query"]
        episodes = [r for r in rows if r["kind"] == "episode_end"]
        self.assertTrue(controller.valid, controller.errors)
        self.assertEqual([r["initial_state_index"] for r in queries], [0, 0, 1, 1])
        self.assertEqual([r["episode_query_index"] for r in queries], [0, 1, 0, 1])
        self.assertEqual([r["task_query_index"] for r in queries], [0, 1, 2, 3])
        self.assertEqual(
            [r["excluded_warmup"] for r in queries], [True, True, True, False]
        )
        self.assertEqual([r["success"] for r in episodes], [True, False])
        self.assertEqual([r["elapsed_ms"] for r in queries], [1.0] * 4)
        self.assertEqual(counters, {"reset": 2, "set_init": 2, "actions": 4})
        self.assertTrue(all(result[1] is None for result in results))
        self.assertIs(results[0][0], states[0])

    def test_cache_condition_and_next_task_warmup(self):
        upstream, cfg, suite, _, _, results, _ = fixture(cache=True)
        controller, sink = install(upstream, label="cache")
        run_task(upstream, cfg, suite, 0)
        run_task(upstream, cfg, suite, 1)
        controller.close()
        queries = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertEqual(
            [r["excluded_warmup"] for r in queries],
            [True, True, True, False, True, True, False, False],
        )
        self.assertEqual([r["process_query_index"] for r in queries], list(range(8)))
        self.assertTrue(controller.valid, controller.errors)
        self.assertTrue(all(result[1] is not None for result in results))

    def test_observer_preserves_in_place_warm_cache_and_episode_reset(self):
        import torch

        outcomes = []
        for observed in (False, True):
            upstream, cfg, suite, _, counters, _, _ = fixture(cache=True)
            fingerprints = []
            returned = []
            retained_caches = []
            rng = torch.Generator().manual_seed(7)

            def get_action(cfg, model, observation, task_description, *, last_caches):
                counters["actions"] += 1
                state = torch.tensor(observation.values, dtype=torch.float32)
                if last_caches is None:
                    cache = {
                        "key": torch.zeros((1, 2, 4, 2), dtype=torch.bfloat16),
                        "value": torch.zeros((1, 2, 4, 2), dtype=torch.float32),
                        "attention": torch.zeros((1, 2, 4, 4), dtype=torch.float32),
                    }
                    retained_caches.append(cache)
                else:
                    self.assertIs(last_caches, retained_caches[-1])
                    cache = last_caches
                cache["key"].add_(state[0])
                cache["value"].add_(state[1])
                cache["attention"].add_(torch.rand((), generator=rng))
                action = cache["key"].float().flatten()[:2] + cache["value"].flatten()[:2]
                result = action, cache
                returned.append(result)
                return result

            def run_episode(
                cfg, env, task_description, model, resize_size, processor, action_head,
                proprio_projector, noisy_action_projector, initial_state, log_file,
            ):
                counters["reset"] += 1
                pointers = None
                cache = None
                for _ in range(2):
                    result = upstream.get_action(
                        cfg, model, initial_state, task_description, last_caches=cache,
                    )
                    self.assertIs(result, returned[-1])
                    action, cache = result
                    current_pointers = tuple(layer.data_ptr() for layer in cache.values())
                    if pointers is not None:
                        self.assertEqual(current_pointers, pointers)
                    pointers = current_pointers
                    fingerprints.append(tuple(
                        tensor.contiguous().view(torch.uint8).numpy().tobytes()
                        for tensor in (action, *cache.values())
                    ))
                return True, [], [], {
                    "episode_time": 1, "episode_step": 2,
                    "episode_task_static_tokens_primary": 0,
                    "episode_task_static_tokens_wrist": 0,
                }

            upstream.get_action = get_action
            upstream.run_episode = run_episode
            controller = install(upstream, label="cache")[0] if observed else None
            try:
                self.assertEqual(run_task(upstream, cfg, suite), (2, 2))
            finally:
                if controller is not None:
                    controller.close()
            self.assertEqual(counters["reset"], 2)
            self.assertEqual(counters["actions"], 4)
            self.assertIsNot(retained_caches[0], retained_caches[1])
            self.assertNotEqual(fingerprints[0], fingerprints[1])
            self.assertIs(upstream.get_action, get_action)
            if controller is not None:
                self.assertTrue(controller.valid, controller.errors)
                self.assertEqual(controller.process_query_index, 4)
            outcomes.append((fingerprints, rng.get_state().numpy().tobytes()))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_common_observer_preserves_all_three_compositions(self):
        import numpy as np

        from georeuse.experiments.temporal_frame_protocol import install_temporal_frame_protocol

        for label in ("full-inference", "cache", "georeuse"):
            outcomes = []
            for timed in (False, True):
                with self.subTest(label=label, timed=timed):
                    random.seed(37)
                    enabled_cache = label != "full-inference"
                    upstream, cfg, suite, _, counters, _, _ = fixture(cache=enabled_cache)
                    original_env = upstream.get_libero_env
                    actions, received, order = [], [], []
                    error = RuntimeError("model action failed")

                    def action(cfg, model, observation, task_description, *, last_caches):
                        order.append("action")
                        counters["actions"] += 1
                        received.append(int(observation["prev_images"][0].item()))
                        if int(observation["full_image"].item()) == 4:
                            raise error
                        result = (object(), object() if enabled_cache else None, random.random())
                        actions.append(result)
                        return result

                    def run_episode(
                        cfg, env, task_description, model, resize_size, processor,
                        action_head, proprio_projector, noisy_action_projector,
                        initial_state, log_file,
                    ):
                        counters["reset"] += 1
                        last = None
                        for query in range(5):
                            frame = np.array([query])
                            observation = {
                                "full_image": frame, "wrist_image": frame,
                                "prev_images": [np.array([-1])] * 2,
                            }
                            try:
                                result = upstream.get_action(
                                    cfg, model, observation, task_description, last_caches=last
                                )
                            except RuntimeError as caught:
                                self.assertIs(caught, error)
                                self.assertEqual(query, 4)
                            else:
                                self.assertIs(result, actions[-1])
                                last = result[1]
                        return True, [], [], {
                            "episode_time": 1, "episode_step": 5,
                            "episode_task_static_tokens_primary": 0,
                            "episode_task_static_tokens_wrist": 0,
                        }

                    upstream.get_action = action
                    upstream.run_episode = run_episode
                    tracer = None
                    if label == "georeuse":
                        tracer = run_libero_subset_eval._install_same_frame_geometry_trace(
                            upstream, trace_path=ROOT / "unused.jsonl", depth_tolerance_m=0.03,
                            kv_trace_detail="none", geometry_trace_detail="none",
                            timing_trace_detail="none", defer_correspondence=True,
                        )
                        upstream.get_libero_env = original_env
                        tracer.set_env(object(), camera_height=256, camera_width=256)
                        tracer._capture_current_frames = lambda: order.append("geometry") or {}
                    install_temporal_frame_protocol(
                        upstream, None, protocol="cache-epoch" if tracer else "faithful-upstream"
                    )
                    installed_action = upstream.get_action
                    if timed:
                        controller, sink = install(
                            upstream, label=label, synchronize=lambda: order.append("sync")
                        )
                    self.assertEqual(run_task(upstream, cfg, suite), (2, 2))
                    outcomes.append((received, counters.copy(), [item[2] for item in actions]))
                    if timed:
                        controller.close()
                        self.assertIs(upstream.get_action, installed_action)
                        rows = [json.loads(line) for line in sink.getvalue().splitlines()]
                        queries = [row for row in rows if row["kind"] == "query"]
                        self.assertEqual([row["initial_state_index"] for row in queries],
                                         [0] * 5 + [1] * 5)
                        self.assertEqual([row["error_type"] for row in queries],
                                         ([None] * 4 + ["RuntimeError"]) * 2)
                        self.assertEqual([row["excluded_warmup"] for row in queries],
                                         [True] * 3 + [False] * 7)
                        self.assertFalse(controller.valid)
                        self.assertEqual(
                            order, (["sync", "geometry", "action", "sync"] if tracer
                                    else ["sync", "action", "sync"]) * 10,
                        )
            self.assertEqual(len(outcomes), 2)
            self.assertEqual(outcomes[0], outcomes[1])
            self.assertEqual(outcomes[0][0], ([-1, 0, 1, 2, 3] if label == "georeuse"
                                             else [-1] * 5) * 2)

    def test_geometry_deferral_cli_requires_trace_off_candidate_condition(self):
        args = [
            "eval", "--openvla-oft-dir", ".", "--pretrained-checkpoint", ".",
            "--local-log-dir", ".", "--defer-geometry-correspondence",
        ]
        with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_libero_subset_eval.parse_args()
        args.extend([
            "--use-vla-cache", "true", "--temporal-frame-protocol", "cache-epoch",
            "--georeuse-cache-mode", "kv-transport-inline-filter-dynamic-wrist-risk",
            "--vla-cache-geometry-trace", "unused.jsonl", "--vla-cache-geometry-trace-detail",
            "none", "--kv-transport-trace-detail", "none",
        ])
        with patch.object(sys, "argv", args):
            self.assertTrue(run_libero_subset_eval.parse_args().defer_geometry_correspondence)

    def test_values_objects_rng_and_policy_counters_unchanged(self):
        outcomes = []
        for enabled in (False, True):
            random.seed(321)
            upstream, cfg, suite, states, counters, results, custom_rng = fixture()
            original_state_values = [state.values for state in states]
            cfg_values = vars(cfg).copy()
            original_functions = {
                name: getattr(upstream, name)
                for name in (
                    "run_task",
                    "load_initial_states",
                    "run_episode",
                    "get_action",
                )
            }
            controller = install(upstream)[0] if enabled else None
            result = run_task(upstream, cfg, suite)
            outcomes.append(
                (
                    result,
                    counters.copy(),
                    [r[2:] for r in results],
                    random.getstate(),
                    custom_rng.getstate(),
                )
            )
            if controller is not None:
                controller.close()
            self.assertEqual(vars(cfg), cfg_values)
            self.assertEqual([state.values for state in states], original_state_values)
            self.assertTrue(
                all(getattr(upstream, n) is f for n, f in original_functions.items())
            )
            self.assertTrue(
                all(r[0] is states[index // 2] for index, r in enumerate(results))
            )
        self.assertEqual(outcomes[0], outcomes[1])

    def test_original_exception_identity_preserved_and_failure_recorded(self):
        error = RuntimeError("policy failure")
        upstream, cfg, suite, _, counters, _, _ = fixture(action_error=error)
        controller, sink = install(upstream)
        with self.assertRaises(RuntimeError) as raised:
            run_task(upstream, cfg, suite)
        self.assertIs(raised.exception, error)
        controller.close()
        rows = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertFalse(controller.valid)
        self.assertFalse(rows[0]["succeeded"])
        self.assertEqual(rows[0]["error_type"], "RuntimeError")
        self.assertTrue(
            next(row for row in rows if row["kind"] == "episode_end")["raised"]
        )
        self.assertEqual(rows[-1]["kind"], "timing_status")
        self.assertFalse(rows[-1]["valid"])
        self.assertEqual(counters["actions"], 1)

    def test_duplicate_states_fail_closed_without_changing_outcomes(self):
        upstream, cfg, suite, _, _, _, _ = fixture(duplicate=True)
        controller, sink = install(upstream)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 2))
        controller.close()
        queries = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertFalse(controller.valid)
        self.assertTrue(all(not row["association_known"] for row in queries))
        self.assertTrue(all(row["initial_state_index"] is None for row in queries))

    def test_wrong_mode_unknown_not_policy_change(self):
        upstream, cfg, suite, _, _, _, _ = fixture(cache=True)
        controller, sink = install(upstream, label="full-inference")
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        self.assertFalse(controller.valid)
        self.assertIn('"association_known": false', sink.getvalue())

    def test_wrong_source_pin_rejected_before_hooks(self):
        upstream, *_ = fixture()
        originals = {
            name: getattr(upstream, name)
            for name in ("run_task", "load_initial_states", "run_episode", "get_action")
        }
        pins = loaded_function_pins(upstream)
        pins[next(iter(pins))] = "0" * 64
        with self.assertRaises(ValueError):
            install_baseline_query_timing(
                upstream,
                enabled=True,
                sink=io.StringIO(),
                synchronize=lambda: None,
                label="full-inference",
                expected_sources=pins,
            )
        self.assertTrue(all(getattr(upstream, n) is f for n, f in originals.items()))

    def test_double_install_rejected_and_close_idempotent(self):
        upstream, *_ = fixture()
        controller, _ = install(upstream)
        with self.assertRaises(ValueError):
            install(upstream)
        controller.close()
        controller.close()

    def test_foreign_hook_replacement_not_overwritten(self):
        upstream, *_ = fixture()
        controller, sink = install(upstream)
        replacement = lambda *args, **kwargs: None
        upstream.get_action = replacement
        controller.close()
        self.assertIs(upstream.get_action, replacement)
        self.assertFalse(controller.valid)
        self.assertFalse(sink.closed)

    def test_inner_wrapper_rebinding_during_action_invalidates_timing_only(self):
        upstream, cfg, suite, _, counters, results, _ = fixture()
        original = upstream.get_action

        def foreign():
            raise AssertionError("A declaration change must never be called by the observer")

        @functools.wraps(original)
        def inner(*args, **kwargs):
            result = original(*args, **kwargs)
            inner.__wrapped__ = foreign
            return result

        @functools.wraps(inner)
        def outer(*args, **kwargs):
            return inner(*args, **kwargs)

        upstream.get_action = outer
        controller, sink = install(upstream)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        self.assertIs(upstream.get_action, outer)
        self.assertIs(inner.__wrapped__, foreign)
        self.assertEqual(counters["actions"], 4)
        self.assertEqual(len(results), 4)
        self.assertIn("Callable ownership changed during evaluation", controller.errors)
        queries = [row for row in map(json.loads, sink.getvalue().splitlines())
                   if row["kind"] == "query"]
        self.assertEqual(len(queries), 4)
        self.assertTrue(all(row["succeeded"] and not row["timing_valid"] for row in queries))

    def test_sink_failure_does_not_change_policy_result(self):
        class FailingSink:
            def write(self, text):
                raise OSError("full")

        upstream, cfg, suite, _, _, _, _ = fixture()
        controller, _ = install(upstream, sink=FailingSink())
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        self.assertFalse(controller.valid)
        self.assertTrue(
            any("Trace write failed" in error for error in controller.errors)
        )

    def test_synchronization_failure_does_not_change_policy_result(self):
        def fail():
            raise RuntimeError("sync unavailable")

        upstream, cfg, suite, _, _, _, _ = fixture()
        controller, sink = install(upstream, synchronize=fail)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        self.assertFalse(controller.valid)
        queries = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertTrue(all(not row["timing_valid"] for row in queries))

    def test_trace_write_excluded_from_measured_latency(self):
        ticks = [0]

        class SlowSink(io.StringIO):
            def write(self, text):
                ticks[0] += 100_000_000
                return super().write(text)

        def clock():
            ticks[0] += 1_000_000
            return ticks[0]

        upstream, cfg, suite, _, _, _, _ = fixture()
        controller, sink = install(upstream, sink=SlowSink(), clock=clock)
        run_task(upstream, cfg, suite)
        controller.close()
        queries = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertEqual([row["elapsed_ms"] for row in queries], [1.0] * 4)

    def test_configuration_mutation_is_unknown_and_original_values_retained(self):
        upstream, cfg, suite, _, _, _, _ = fixture()
        original = upstream.get_action

        def mutate(cfg, *args, **kwargs):
            result = original(cfg, *args, **kwargs)
            cfg.seed += 1
            return result

        upstream.get_action = mutate
        controller, sink = install(upstream)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        self.assertEqual(cfg.seed, 11)
        self.assertFalse(controller.valid)
        queries = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertTrue(all(not row["association_known"] for row in queries))

    def test_state_mutation_between_load_and_episode_is_unknown(self):
        upstream, cfg, suite, states, _, _, _ = fixture()
        original_env = upstream.get_libero_env

        def mutate(*args, **kwargs):
            states[0].values = (9, 10)
            return original_env(*args, **kwargs)

        upstream.get_libero_env = mutate
        controller, sink = install(upstream)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 0))
        controller.close()
        self.assertFalse(controller.valid)
        queries = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertFalse(queries[0]["association_known"])
        self.assertIsNone(queries[0]["initial_state_index"])

    def test_active_close_rejected_without_restoring_in_flight_hooks(self):
        upstream, cfg, suite, _, _, _, _ = fixture()
        original = upstream.get_action
        holders = []

        def attempt_close(cfg, *args, **kwargs):
            with self.assertRaises(ValueError):
                holders[0].close()
            self.assertFalse(holders[0].closed)
            return original(cfg, *args, **kwargs)

        upstream.get_action = attempt_close
        controller, _ = install(upstream)
        holders.append(controller)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        self.assertTrue(controller.valid, controller.errors)

    def test_closed_wrapper_alias_is_noop(self):
        upstream, cfg, _, states, counters, _, _ = fixture()
        controller, sink = install(upstream)
        alias = upstream.get_action
        controller.close()
        closed_trace = sink.getvalue()
        self.assertIs(alias(cfg, observation=states[0])[0], states[0])
        self.assertEqual(counters["actions"], 1)
        self.assertEqual(sink.getvalue(), closed_trace)
        self.assertEqual(controller.process_query_index, 0)

    def test_query_outside_episode_retains_result_with_unknown_association(self):
        upstream, cfg, _, states, _, _, _ = fixture()
        controller, sink = install(upstream)
        self.assertIs(upstream.get_action(cfg, observation=states[0])[0], states[0])
        controller.close()
        row = json.loads(sink.getvalue().splitlines()[0])
        self.assertFalse(row["association_known"])
        self.assertIsNone(row["initial_state_index"])
        self.assertFalse(controller.valid)

    def test_invalid_latency_not_reported_as_valid(self):
        upstream, cfg, suite, _, _, _, _ = fixture()
        controller, sink = install(upstream, clock=lambda: 0)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        rows = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertTrue(
            all(row["elapsed_ms"] is None and not row["timing_valid"] for row in rows)
        )
        self.assertFalse(controller.valid)

    def test_partial_install_failure_restores_only_owned_functions(self):
        class RejectEpisodeHook(ModuleType):
            def __setattr__(self, name, value):
                if name == "run_episode" and getattr(
                    value, "_georeuse_baseline_timing", False
                ):
                    raise RuntimeError("installation blocked")
                super().__setattr__(name, value)

        upstream, *_ = fixture()
        originals = {
            name: getattr(upstream, name)
            for name in ("run_task", "load_initial_states", "run_episode", "get_action")
        }
        upstream.__class__ = RejectEpisodeHook
        with self.assertRaises(RuntimeError):
            install(upstream)
        self.assertTrue(
            all(getattr(upstream, name) is fn for name, fn in originals.items())
        )

    def test_short_initial_state_table_keeps_original_error(self):
        upstream, cfg, suite, states, _, _, _ = fixture()
        states.pop()
        controller, _ = install(upstream)
        with self.assertRaises(IndexError):
            run_task(upstream, cfg, suite)
        controller.close()
        self.assertFalse(controller.valid)

    def test_deleted_foreign_attribute_not_recreated(self):
        upstream, *_ = fixture()
        controller, sink = install(upstream)
        del upstream.get_action
        controller.close()
        self.assertFalse(hasattr(upstream, "get_action"))
        self.assertFalse(controller.valid)
        self.assertFalse(json.loads(sink.getvalue())["valid"])

    def test_summary_is_private_copy_and_preserves_source_pins(self):
        upstream, *_ = fixture()
        controller, _ = install(upstream)
        summary = controller.summary()
        summary["source_pins"].clear()
        summary["errors"].append("external edit")
        self.assertTrue(controller.source_pins)
        self.assertEqual(controller.errors, [])
        controller.close()
        self.assertTrue(controller.summary()["closed"])

    def test_reset_exception_before_query_keeps_exception_and_invalidates_case(self):
        upstream, cfg, suite, _, _, _, _ = fixture()
        cfg.num_trials_per_task = 1
        error = RuntimeError("reset failure")

        def run_episode(cfg, *args, **kwargs):
            raise error

        upstream.run_episode = run_episode
        controller, sink = install(upstream)
        with self.assertRaises(RuntimeError) as raised:
            run_task(upstream, cfg, suite)
        self.assertIs(raised.exception, error)
        controller.close()
        self.assertFalse(controller.valid)
        self.assertEqual(controller.process_query_index, 0)
        self.assertFalse(json.loads(sink.getvalue().splitlines()[-1])["valid"])

    def test_model_setting_mutation_invalidates_association(self):
        upstream, cfg, suite, _, _, _, _ = fixture()
        original = upstream.get_action

        def mutate(cfg, *args, **kwargs):
            result = original(cfg, *args, **kwargs)
            cfg.env_img_res += 1
            return result

        upstream.get_action = mutate
        controller, sink = install(upstream)
        self.assertEqual(run_task(upstream, cfg, suite), (2, 1))
        controller.close()
        self.assertEqual(cfg.env_img_res, 260)
        self.assertFalse(controller.valid)
        queries = [
            json.loads(line)
            for line in sink.getvalue().splitlines()
            if json.loads(line)["kind"] == "query"
        ]
        self.assertTrue(all(not row["timing_valid"] for row in queries))


if __name__ == "__main__":
    unittest.main()
