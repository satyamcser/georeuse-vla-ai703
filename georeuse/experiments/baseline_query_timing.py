"""Opt-in baseline timing with witnessed task/episode/initial-state association."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import time
from pathlib import Path
from types import FunctionType

FUNCTIONS = ("run_task", "load_initial_states", "run_episode", "get_action")
CONFIG_FIELDS = (
    "use_vla_cache",
    "seed",
    "num_trials_per_task",
    "initial_states_path",
    "model_family",
    "task_suite_name",
    "env_img_res",
    "center_crop",
    "num_open_loop_steps",
    "num_steps_wait",
    "load_in_8bit",
    "load_in_4bit",
    "use_proprio",
    "use_l1_regression",
    "use_film",
    "use_diffusion",
    "pretrained_checkpoint",
    "unnorm_key",
)


def loaded_function_pins(upstream):
    """Include every Python wrapper in the actual callable chains, before hooks."""
    pins = {}
    for name in FUNCTIONS:
        function = getattr(upstream, name)
        seen = set()
        while function is not None:
            if id(function) in seen:
                raise ValueError("Cyclic callable wrapper chain")
            seen.add(id(function))
            source = inspect.getsourcefile(function)
            if source is None:
                raise ValueError("Unsupported non-Python callable")
            path = Path(source).resolve()
            pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            function = getattr(function, "__wrapped__", None)
    return pins


def state_fingerprint(state):
    shape = [int(dimension) for dimension in state.shape]
    if len(shape) != 1 or shape[0] <= 0:
        raise ValueError("Initial state must be a nonempty vector")
    return {
        "shape": shape,
        "dtype": str(state.dtype),
        "sha256": hashlib.sha256(state.tobytes(order="C")).hexdigest(),
    }


class BaselineQueryTiming:
    """Diagnostic failures invalidate evidence without changing policy returns.

    Install after evaluator setup, in the caller's own process. The caller owns
    the sink and must pin the remaining model/runtime sources separately.
    """

    def __init__(self, upstream, sink, synchronize, label, expected_sources, clock, verify_hooks=None):
        if label not in ("full-inference", "cache", "georeuse"):
            raise ValueError("Unknown timing label")
        if sink is None or not callable(synchronize):
            raise ValueError("Enabled timing requires a sink and synchronizer")
        pins = loaded_function_pins(upstream)
        if not expected_sources or pins != expected_sources:
            raise ValueError("Loaded function pins must match before installing hooks")
        originals = {name: getattr(upstream, name) for name in FUNCTIONS}
        if any(
            getattr(function, "_georeuse_baseline_timing", False)
            for function in originals.values()
        ):
            raise ValueError("Baseline timing already installed")
        self.upstream = upstream
        self.sink = sink
        self.synchronize = synchronize
        self.label = label
        self.clock = clock
        self._verify_hooks = verify_hooks
        self.source_pins = pins
        self.valid = True
        self.errors = []
        self.process_query_index = 0
        self.task = None
        self.episode = None
        self.closed = False
        self._originals = originals
        self._signatures = {
            name: inspect.signature(fn) for name, fn in originals.items()
        }
        self._wrappers = {}
        for name, callback in zip(
            FUNCTIONS,
            (
                self._run_task,
                self._load_initial_states,
                self._run_episode,
                self._get_action,
            ),
            strict=True,
        ):

            @functools.wraps(originals[name])
            def wrapped(*args, _name=name, _callback=callback, **kwargs):
                if self.closed:
                    return self._originals[_name](*args, **kwargs)
                return _callback(_name, args, kwargs)

            wrapped._georeuse_baseline_timing = True
            self._wrappers[name] = wrapped
        self._action_links = []
        action = self._wrappers["get_action"]
        while type(action) is FunctionType:
            if len(self._action_links) >= 16:
                raise ValueError("Action wrapper chain exceeds ownership bound")
            next_action = vars(action).get("__wrapped__")
            self._action_links.append((action, action.__code__, next_action))
            action = next_action
        try:
            for name, wrapper in self._wrappers.items():
                setattr(upstream, name, wrapper)
        except Exception:
            self._restore_owned()
            raise

    def _unknown(self, reason):
        self.valid = False
        if reason not in self.errors:
            self.errors.append(reason)

    def _ownership_intact(self):
        intact = all(
            getattr(self.upstream, name, None) is wrapper
            for name, wrapper in self._wrappers.items()
        ) and all(
            function.__code__ is code and vars(function).get("__wrapped__") is predecessor
            for function, code, predecessor in self._action_links
        )
        if self._verify_hooks is not None:
            try:
                self._verify_hooks()
            except Exception as error:  # noqa: BLE001 - Never mask an action result or error.
                self._unknown(f"Condition hook verification failed: {error}")
                return False
        return intact

    def _emit(self, row):
        try:
            self.sink.write(json.dumps(row, sort_keys=True) + "\n")
        except Exception as error:  # noqa: BLE001 - A diagnostic sink must not change policy results.
            self._unknown(f"Trace write failed: {type(error).__name__}")

    def _arguments(self, name, args, kwargs):
        try:
            values = self._signatures[name].bind(*args, **kwargs)
            values.apply_defaults()
            return values.arguments
        except TypeError:
            self._unknown("Unsupported callable arguments")
            return {}

    def _config(self, cfg):
        try:
            return tuple(getattr(cfg, name, None) for name in CONFIG_FIELDS)
        except Exception:  # noqa: BLE001 - Passive property failures invalidate evidence only.
            self._unknown("Configuration cannot be passively read")
            return (None,) * len(CONFIG_FIELDS)

    def _run_task(self, name, args, kwargs):
        bound = self._arguments(name, args, kwargs)
        cfg = bound.get("cfg")
        snapshot = self._config(cfg)
        previous = self.task
        task_id = bound.get("task_id")
        known = (
            previous is None
            and type(task_id) is int
            and task_id >= 0
            and type(snapshot[0]) is bool
            and snapshot[0] == (self.label != "full-inference")
            and type(snapshot[1]) is int
            and type(snapshot[2]) is int
            and snapshot[2] > 0
            and snapshot[3] == "DEFAULT"
        )
        if not known:
            self._unknown("Unsupported or nested baseline task context")
        self.task = {
            "task_id": task_id,
            "cfg": cfg,
            "snapshot": snapshot,
            "known": known,
            "states": None,
            "episode_calls": 0,
            "query_index": 0,
        }
        try:
            return self._originals[name](*args, **kwargs)
        finally:
            if known and self.task["episode_calls"] != snapshot[2]:
                self._unknown("Task did not execute all planned episodes")
            self.task = previous
            if previous is not None:
                previous["known"] = False

    def _load_initial_states(self, name, args, kwargs):
        result = self._originals[name](*args, **kwargs)
        try:
            bound = self._arguments(name, args, kwargs)
            task = self.task
            if (
                task is None
                or bound.get("cfg") is not task["cfg"]
                or bound.get("task_id") != task["task_id"]
            ):
                raise ValueError("Initial-state loader has no matching task")
            states, custom = result
            if custom is not None or task["states"] is not None:
                raise ValueError("Unsupported/repeated initial-state load")
            count = task["snapshot"][2]
            task["states"] = [
                state_fingerprint(states[index]) for index in range(count)
            ]
        except Exception as error:  # noqa: BLE001 - Unsupported state objects remain policy-owned.
            self._unknown(f"Initial-state witness unavailable: {type(error).__name__}")
            if self.task is not None:
                self.task["known"] = False
        return result

    def _run_episode(self, name, args, kwargs):
        bound = self._arguments(name, args, kwargs)
        task = self.task
        previous = self.episode
        episode_index = task["episode_calls"] if task is not None else None
        if task is not None:
            task["episode_calls"] += 1
        fingerprint = None
        known = False
        try:
            fingerprint = state_fingerprint(bound.get("initial_state"))
            matches = [
                index
                for index, value in enumerate(task["states"])
                if value == fingerprint
            ]
            known = (
                previous is None
                and task["known"]
                and bound.get("cfg") is task["cfg"]
                and self._config(bound.get("cfg")) == task["snapshot"]
                and matches == [episode_index]
            )
        except Exception as error:  # noqa: BLE001 - Missing witnesses cannot change episode execution.
            self._unknown(f"Episode state witness unavailable: {type(error).__name__}")
        if not known:
            self._unknown("Episode initial-state index is not uniquely witnessed")
        self.episode = {
            "episode_call_index": episode_index,
            "initial_state_index": episode_index if known else None,
            "initial_state": fingerprint,
            "known": known,
            "query_index": 0,
        }
        result = None
        raised = False
        try:
            result = self._originals[name](*args, **kwargs)
            return result
        except BaseException:
            raised = True
            self._unknown("Episode raised")
            raise
        finally:
            success = (
                result[0]
                if isinstance(result, tuple) and result and type(result[0]) is bool
                else None
            )
            self._emit(
                {
                    "kind": "episode_end",
                    "label": self.label,
                    "task_id": task["task_id"] if task is not None else None,
                    "seed": task["snapshot"][1] if task is not None else None,
                    **self.episode,
                    "success": success,
                    "raised": raised,
                }
            )
            self.episode = previous
            if previous is not None:
                previous["known"] = False

    def _get_action(self, name, args, kwargs):
        task, episode = self.task, self.episode
        known = (
            task is not None
            and episode is not None
            and task["known"]
            and episode["known"]
        )
        if known:
            bound = self._arguments(name, args, kwargs)
            known = (
                bound.get("cfg") is task["cfg"]
                and self._config(bound.get("cfg")) == task["snapshot"]
            )
        if not self._ownership_intact():
            known = False
            self._unknown("Callable ownership changed during evaluation")
        if not known:
            self._unknown("Action query lacks a compatible episode/configuration")
        process_index = self.process_query_index
        task_index = task["query_index"] if task is not None else None
        episode_index = episode["query_index"] if episode is not None else None
        started = None
        elapsed = None
        succeeded = False
        error_type = None
        try:
            self.synchronize()
            started = self.clock()
        except Exception as error:  # noqa: BLE001 - Diagnostic callbacks must not replace policy errors.
            self._unknown(f"Timing start failed: {type(error).__name__}")
        try:
            result = self._originals[name](*args, **kwargs)
            succeeded = True
            return result
        except BaseException as error:
            error_type = type(error).__name__
            self._unknown("Action query raised")
            raise
        finally:
            try:
                self.synchronize()
                ended = self.clock()
                if started is not None:
                    elapsed = (ended - started) / 1_000_000.0
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        elapsed = None
                        self._unknown("Invalid query latency")
            except Exception as error:  # noqa: BLE001 - Preserve the original query result or exception.
                self._unknown(f"Timing end failed: {type(error).__name__}")
            if not self._ownership_intact():
                known = False
                self._unknown("Callable ownership changed during evaluation")
            if task is not None and self._config(task["cfg"]) != task["snapshot"]:
                known = False
                task["known"] = False
                self._unknown("Configuration changed during evaluation")
            row = {
                "kind": "query",
                "label": self.label,
                "task_id": task["task_id"] if task is not None else None,
                "seed": task["snapshot"][1] if task is not None else None,
                "episode_call_index": episode["episode_call_index"]
                if episode is not None
                else None,
                "initial_state_index": episode["initial_state_index"]
                if known
                else None,
                "initial_state": episode["initial_state"]
                if episode is not None
                else None,
                "process_query_index": process_index,
                "task_query_index": task_index,
                "episode_query_index": episode_index,
                "excluded_warmup": process_index < 3
                or task_index is None
                or task_index < 2,
                "elapsed_ms": elapsed,
                "succeeded": succeeded,
                "error_type": error_type,
                "association_known": bool(known),
                "timing_valid": elapsed is not None and succeeded and bool(known),
            }
            self._emit(row)
            self.process_query_index += 1
            if task is not None:
                task["query_index"] += 1
            if episode is not None:
                episode["query_index"] += 1

    def _restore_owned(self):
        for name, wrapper in self._wrappers.items():
            if getattr(self.upstream, name, None) is wrapper:
                setattr(self.upstream, name, self._originals[name])
            else:
                self._unknown(f"Callable ownership changed: {name}")

    def summary(self):
        return {
            "kind": "timing_status",
            "label": self.label,
            "valid": self.valid,
            "errors": list(self.errors),
            "process_queries": self.process_query_index,
            "source_pins": dict(self.source_pins),
            "closed": self.closed,
        }

    def close(self):
        if self.closed:
            return
        if self.task is not None or self.episode is not None:
            raise ValueError("Cannot close timing during an active episode/task")
        if self.process_query_index == 0:
            self._unknown("No action queries captured")
        if not self._ownership_intact():
            self._unknown("Callable ownership changed during evaluation")
        self._restore_owned()
        self.closed = True
        self._emit(self.summary())


def install_baseline_query_timing(
    upstream,
    *,
    enabled=False,
    sink=None,
    synchronize=None,
    label=None,
    expected_sources=None,
    clock=time.perf_counter_ns,
    verify_hooks=None,
):
    if not enabled:
        return None
    return BaselineQueryTiming(
        upstream, sink, synchronize, label, expected_sources, clock, verify_hooks
    )
