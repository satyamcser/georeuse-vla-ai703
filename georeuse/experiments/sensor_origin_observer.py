"""Private sensor-origin metadata for the pinned Observable contract, not a policy."""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OBSERVABLE_SHA = "439a08b80ae70ecf683206167c341d81704b6abf8a41cae5a30137bc2eb4951c"
CAMERA_SENSOR_SHA = "47bc637ca19b044674075b14c32b3e1cdc827703c74bcec865127e2b51d14972"


def source_pin(function):
    path = Path(inspect.getfile(function))
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fingerprint(value):
    if not isinstance(value, np.ndarray) or value.dtype.hasobject:
        raise ValueError("Only numeric array observations are supported")
    return (value.shape, value.dtype.str, hashlib.sha256(value.tobytes()).hexdigest())


@dataclass(frozen=True)
class _Binding:
    value: np.ndarray
    fingerprint: tuple
    origin: dict

    def matches(self, value):
        return value is self.value and fingerprint(value) == self.fingerprint


class SensorOriginObserver:
    """Instance-scoped hooks; only verified default camera sensor paths are known.

    ``camera_pairs`` maps RGB observable names to their shared depth-cache names.
    ``state_reader`` must read passive state only, without calling the simulator.
    Origins describe successful sensor invocations, not calibrated ray validity.
    """

    def __init__(self, observables, camera_pairs, state_reader):
        self.observables = observables
        self.camera_pairs = dict(camera_pairs)
        self.state_reader = state_reader
        self.bindings = {}
        self.shared_depth = {}
        self.events = []
        self.hooks = {}
        self.pins = {}
        self.settings = {}
        self.defaults = {}
        self.sequence = 0
        self.closed = False
        names = set(camera_pairs) | set(camera_pairs.values())
        if not camera_pairs or len(names) != 2 * len(camera_pairs):
            raise ValueError("Distinct RGB/depth camera pairs are required")
        # Preflight every owner before installing any hook.
        for name in sorted(names):
            observable = observables[name]
            if observable.name != name:
                raise ValueError("Observable name does not match registry")
            if "update" in vars(observable) or "reset" in vars(observable):
                raise ValueError("Observable instance already owns a hook")
            update = observable.update
            pin = source_pin(update)
            reset_pin = source_pin(observable.reset)
            if pin["sha256"] != OBSERVABLE_SHA or reset_pin["sha256"] != OBSERVABLE_SHA:
                raise ValueError("Unsupported Observable source")
            sensor_pin = source_pin(observable._sensor)
            if sensor_pin["sha256"] != CAMERA_SENSOR_SHA:
                raise ValueError("Unsupported camera sensor source")
            sensor = observable._sensor
            closure = inspect.getclosurevars(sensor).nonlocals
            rgb = name in camera_pairs
            expected = "camera_rgb" if rgb else "camera_depth"
            if sensor.__code__.co_name != expected:
                raise ValueError("Unsupported camera sensor function")
            if rgb:
                camera = closure.get("cam_name")
                depth = camera_pairs[name]
                if (
                    name != f"{camera}_image"
                    or depth != f"{camera}_depth"
                    or closure.get("depth_sensor_name") != depth
                    or closure.get("cam_d") is not True
                    or closure.get("convention") not in (-1, 1)
                ):
                    raise ValueError("Unsupported RGB/depth closure mapping")
            elif closure.get("depth_sensor_name") != name:
                raise ValueError("Unsupported shared depth-cache name")
            self.pins[name] = {"update": pin, "reset": reset_pin, "sensor": sensor_pin}
            defaults = type(observable).update.__globals__
            self.defaults[name] = {
                field: defaults[default]
                for field, default in (
                    ("_corrupter", "NO_CORRUPTION"),
                    ("_filter", "NO_FILTER"),
                    ("_delayer", "NO_DELAY"),
                )
            }
            for field, function in self.defaults[name].items():
                default_pin = source_pin(function)
                if default_pin["sha256"] != OBSERVABLE_SHA:
                    raise ValueError("Unsupported Observable default transform source")
                actual = getattr(observable, field)
                try:
                    actual_pin = source_pin(actual)
                except (OSError, TypeError):
                    actual_pin = {"unknown": "uninspectable_transform_source"}
                self.pins[name][field] = actual_pin
            self.settings[name] = {
                "sampling_timestep": observable._sampling_timestep,
                "enabled": observable._enabled,
                "active": observable._active,
                "data_shape": tuple(observable._data_shape),
                "default_transforms": all(
                    getattr(observable, field) is function
                    for field, function in self.defaults[name].items()
                ),
            }
        try:
            for name in sorted(names):
                self._install(name, observables[name])
        except BaseException:
            self.close()
            raise

    def _invalidate(self, name, reason):
        self.bindings.pop(name, None)
        self.shared_depth.pop(name, None)
        if name in self.camera_pairs:
            depth = self.camera_pairs[name]
            self.shared_depth.pop(depth, None)
            self.bindings.pop(depth, None)
        self.events.append({"observable": name, "known": False, "reason": reason})

    def _safe_invalidate(self, name, reason):
        try:
            self._invalidate(name, reason)
        except Exception:
            self.bindings.clear()
            self.shared_depth.clear()

    def _supported(self, name, observable, sensor):
        update = type(observable).update
        return (
            self.observables.get(name) is observable
            and update is self.hooks[name]["class_update"]
            and type(observable).reset is self.hooks[name]["class_reset"]
            and sensor is self.hooks[name]["sensor"]
            and sensor.__code__ is self.hooks[name]["sensor_code"]
            and all(
                getattr(observable, field) is function
                for field, function in self.defaults[name].items()
            )
            and observable._current_delay == 0
        )

    def _install(self, name, observable):
        original_update = observable.update
        original_reset = observable.reset
        original_sensor = observable._sensor

        @functools.wraps(original_reset)
        def reset(*args, **kwargs):
            self._safe_invalidate(name, "observable_reset")
            return original_reset(*args, **kwargs)

        @functools.wraps(original_update)
        def update(*args, **kwargs):
            if self.closed:
                return original_update(*args, **kwargs)
            sensor = observable._sensor
            calls = []
            try:
                supported = self._supported(name, observable, sensor)
            except Exception:
                supported = False

            @functools.wraps(sensor)
            def sample(cache):
                before = None
                try:
                    before = copy.deepcopy(self.state_reader())
                except Exception:
                    pass
                result = sensor(cache)
                try:
                    after = copy.deepcopy(self.state_reader())
                    if before is None or not supported:
                        raise ValueError("Unsupported sampling context")
                    if name in self.camera_pairs:
                        self.sequence += 1
                        origin = {
                            "sample_sequence": self.sequence,
                            "render_sensor": name,
                            "state_before": before,
                            "state_after": after,
                            "physical_registration_validated": False,
                        }
                        depth_name = self.camera_pairs[name]
                        depth = cache.get(depth_name)
                        self.shared_depth[depth_name] = _Binding(
                            depth, fingerprint(depth), copy.deepcopy(origin)
                        )
                    else:
                        binding = self.shared_depth.get(name)
                        if binding is None or not binding.matches(result):
                            raise ValueError("Unverified shared depth render origin")
                        origin = copy.deepcopy(binding.origin)
                    calls.append((np.array(result, copy=True), origin))
                except Exception:
                    calls.append(None)
                    self._safe_invalidate(name, "unsupported_sensor_origin")
                return result

            observable._sensor = sample
            try:
                result = original_update(*args, **kwargs)
            except BaseException:
                self._safe_invalidate(name, "partial_failed_update")
                raise
            finally:
                if observable._sensor is sample:
                    observable._sensor = sensor
                else:
                    self._safe_invalidate(name, "sensor_hook_ownership_changed")
                    supported = False
            try:
                value = observable._current_observed_value
                if not supported:
                    self._invalidate(name, "unsupported_sensor_or_transform")
                elif len(calls) == 1 and calls[0] is not None:
                    raw, origin = calls[0]
                    if fingerprint(value) != fingerprint(raw):
                        self._invalidate(name, "post_update_value_mismatch")
                    else:
                        self.bindings[name] = _Binding(value, fingerprint(value), origin)
                        if name not in self.camera_pairs:
                            cache = kwargs.get("obs_cache", args[1] if len(args) > 1 else None)
                            cached = cache.get(name) if cache is not None else None
                            if fingerprint(cached) != fingerprint(value):
                                raise ValueError("Unverified post-update depth cache")
                            # The pinned update makes a new cache copy after reading depth.
                            self.shared_depth[name] = _Binding(cached, fingerprint(cached), origin)
                        self.events.append(
                            {"observable": name, "known": True, **copy.deepcopy(origin)}
                        )
                elif calls:
                    self._invalidate(name, "ambiguous_sample_count")
                else:
                    binding = self.bindings.get(name)
                    if binding is None or not binding.matches(value):
                        self._invalidate(name, "unverified_unsampled_value")
            except Exception:
                self._safe_invalidate(name, "metadata_failure")
            return result

        self.hooks[name] = {
            "observable": observable,
            "update": update,
            "reset": reset,
            "sensor": original_sensor,
            "sensor_code": original_sensor.__code__,
            "class_update": type(observable).update,
            "class_reset": type(observable).reset,
        }
        observable.update = update
        observable.reset = reset

    def lookup(self, name, value):
        """Copies/views/equal bytes alone never prove observation lineage."""
        try:
            hook = self.hooks[name]
            observable = hook["observable"]
            binding = self.bindings.get(name)
            if (
                self.closed
                or self.observables.get(name) is not observable
                or observable.update is not hook["update"]
                or not self._supported(name, observable, observable._sensor)
                or binding is None
                or value is not observable._current_observed_value
                or not binding.matches(value)
            ):
                return {"known": False, "reason": "unverified_observation_lineage"}
            return {"known": True, **copy.deepcopy(binding.origin)}
        except Exception:
            return {"known": False, "reason": "metadata_failure"}

    def close(self):
        self.closed = True
        for hook in self.hooks.values():
            observable = hook["observable"]
            for method in ("update", "reset"):
                if vars(observable).get(method) is hook[method]:
                    delattr(observable, method)
        self.bindings.clear()
        self.shared_depth.clear()


def install_sensor_origin_observer(enabled, observables=None, camera_pairs=None, state_reader=None):
    if not enabled:
        return None
    return SensorOriginObserver(observables, camera_pairs, state_reader)
