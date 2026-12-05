"""Opt-in loader call associations, not a filesystem or weight-state proof."""

from __future__ import annotations

import copy
import functools
import inspect
import re
from pathlib import Path
from types import FunctionType, ModuleType

from analysis.stage1_baseline_input_audit import contained
from georeuse.experiments.baseline_checkpoint_layout import ROOTS
from georeuse.experiments.baseline_runtime_capture import (
    _inspect_callables,
    _same_bindings,
    file_pin,
)


def _endpoint(spec):
    if type(spec) is not tuple or len(spec) != 3:
        raise ValueError("Loader endpoint requires (owner, attribute, parameter)")
    owner, name, parameter = spec
    if not (type(owner) is ModuleType or isinstance(owner, type)):
        raise ValueError("Loader owner must be a module or Python class")
    if type(name) is not str or not name or type(parameter) is not str or not parameter:
        raise ValueError("Explicit loader attribute and parameter required")
    raw = inspect.getattr_static(owner, name)
    if type(raw) not in (FunctionType, classmethod, staticmethod):
        raise ValueError("Unsupported loader descriptor")
    function = raw.__func__ if type(raw) in (classmethod, staticmethod) else raw
    if (
        type(function) is not FunctionType
        or parameter not in inspect.signature(function).parameters
    ):
        raise ValueError("Python loader function and explicit path parameter required")
    if getattr(function, "_georeuse_checkpoint_call", False):
        raise ValueError("Checkpoint call observer already installed")
    return owner, name, parameter, raw, function


def loader_source_pins(endpoints):
    if type(endpoints) is not dict or not endpoints:
        raise ValueError("Explicit loader endpoint roles required")
    functions = [loader_source_pins, file_pin, contained]
    owners = set()
    for role, spec in endpoints.items():
        if type(role) is not str or not role:
            raise ValueError("Nonempty loader roles required")
        owner, name, _, _, function = _endpoint(spec)
        key = id(owner), name
        if key in owners:
            raise ValueError("Duplicate loader endpoint")
        owners.add(key)
        functions.append(function)
    return _inspect_callables(functions)[0]


class CheckpointCallCapture:
    def __init__(self, endpoints, requirements, root, expected_sources):
        self._sources = loader_source_pins(endpoints)
        if (
            type(expected_sources) is not dict
            or not expected_sources
            or any(
                type(path) is not str
                or type(digest) is not str
                or re.fullmatch("[0-9a-f]{64}", digest) is None
                for path, digest in expected_sources.items()
            )
            or self._sources != expected_sources
        ):
            raise ValueError("Loader source pins changed before observation")
        self._root = Path(root).resolve()
        if self._root not in ROOTS:
            raise ValueError("Unauthorized checkpoint call root")
        if type(requirements) is not dict or set(requirements) != set(endpoints):
            raise ValueError("Independent per-role path/count requirements required")
        for paths in requirements.values():
            if type(paths) is not dict or not paths or len(paths) > 256:
                raise ValueError("Nonempty loader path requirements required")
            for path, bounds in paths.items():
                if (
                    type(path) is not str
                    or str(contained(path, self._root)) != path
                    or type(bounds) is not tuple
                    or len(bounds) != 2
                    or any(type(count) is not int for count in bounds)
                    or not 1 <= bounds[0] <= bounds[1] <= 64
                ):
                    raise ValueError("Malformed loader path/count requirement")
        if len(endpoints) > 256:
            raise ValueError("Too many loader roles")
        self._requirements = {role: dict(paths) for role, paths in requirements.items()}
        self._event_budget = sum(
            bounds[1] for paths in requirements.values() for bounds in paths.values()
        )
        if self._event_budget > 4096:
            raise ValueError("Loader event budget exceeded")
        self._hooks = []
        self._bindings = []
        self._active = 0
        self.closed = False
        self.valid = True
        self.errors = []
        self.error_count = 0
        self.events = []
        self.observed_calls = 0
        self.unrecorded_calls = 0
        originals = [(*_endpoint(spec), role) for role, spec in endpoints.items()]
        self._bindings = _inspect_callables([item[4] for item in originals])[1]
        try:
            for owner, name, parameter, raw, function, role in originals:
                wrapper = self._observed(function, role, parameter)
                installed = (
                    type(raw)(wrapper) if isinstance(raw, (classmethod, staticmethod)) else wrapper
                )
                hook = (owner, name, raw, installed, name in vars(owner))
                self._hooks.append(hook)
                setattr(owner, name, installed)
        except BaseException:
            self._restore()
            self._hooks = []
            self._bindings = []
            self.closed = True
            raise

    def _invalidate(self, reason):
        self.valid = False
        self.error_count += 1
        if len(self.errors) < 256:
            self.errors.append(reason)

    def _observed(self, original, role, parameter):
        signature = inspect.signature(original)

        @functools.wraps(original)
        def observed(*args, **kwargs):
            if self.closed:
                return original(*args, **kwargs)
            event = {"role": role, "path": None, "completed": False, "error_type": None}
            self.observed_calls += 1
            if len(self.events) < self._event_budget:
                self.events.append(event)
            else:
                self.unrecorded_calls += 1
                self._invalidate("Loader event budget exhausted; calls not fully recorded")
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                value = bound.arguments[parameter]
                if type(value) not in (str, type(Path())):
                    raise ValueError("Local string or concrete Path loader argument required")
                path = str(contained(value, self._root))
                if path not in self._requirements[role]:
                    raise ValueError("Unplanned loader checkpoint argument")
                event["path"] = path
            except Exception as error:
                self._invalidate(f"Loader argument invalid: {role}:{type(error).__name__}")
            self._active += 1
            try:
                result = original(*args, **kwargs)
            except BaseException as error:
                event["error_type"] = type(error).__name__
                self._invalidate(f"Original loader failed: {role}")
                raise
            finally:
                self._active -= 1
            event["completed"] = True
            return result

        observed._georeuse_checkpoint_call = True
        return observed

    def _owned(self, hook):
        owner, name, _, installed, _ = hook
        return inspect.getattr_static(owner, name, None) is installed

    def validate(self):
        if self.closed or not self.valid:
            raise ValueError("Checkpoint call capture closed or invalid")
        try:
            if not all(self._owned(hook) for hook in self._hooks):
                raise ValueError("Loader hook ownership changed")
            originals = [
                hook[2].__func__ if isinstance(hook[2], (classmethod, staticmethod)) else hook[2]
                for hook in self._hooks
            ]
            functions = [loader_source_pins, file_pin, contained, *originals]
            sources = _inspect_callables(functions)[0]
            if sources != self._sources or not _same_bindings(
                self._bindings, _inspect_callables(originals)[1]
            ):
                raise ValueError("Loader source/callable/code identity changed")
            counts = {
                role: {path: 0 for path in paths} for role, paths in self._requirements.items()
            }
            for event in self.events:
                if not event["completed"] or event["error_type"] is not None:
                    raise ValueError("Incomplete or failed loader call")
                counts[event["role"]][event["path"]] += 1
            for role, paths in self._requirements.items():
                for path, (minimum, maximum) in paths.items():
                    if not minimum <= counts[role][path] <= maximum:
                        raise ValueError(f"Loader call count outside declared bounds: {role}")
        except Exception as error:
            self._invalidate(f"Revalidation failed: {type(error).__name__}")
            raise
        return {**self.summary(), "counts": counts, "call_associations_valid": True}

    def summary(self):
        return copy.deepcopy(
            {
                "scope": "loader argument/completion/count associations only",
                "events": self.events,
                "requirements": self._requirements,
                "source_pins": self._sources,
                "closed": self.closed,
                "valid": self.valid,
                "errors": self.errors,
                "checkpoint_consumption_verified": False,
                "observed_calls": self.observed_calls,
                "unrecorded_calls": self.unrecorded_calls,
                "error_count": self.error_count,
                "loaded_weight_state_verified": False,
                "full_backend_verified": False,
                "stage1_exit_certified": False,
            }
        )

    def _restore(self):
        first_error = None
        for hook in reversed(self._hooks):
            owner, name, raw, _, local = hook
            if self._owned(hook):
                try:
                    if local:
                        setattr(owner, name, raw)
                    else:
                        delattr(owner, name)
                except BaseException as error:
                    first_error = error if first_error is None else first_error
                    self._invalidate(f"Loader restoration failed: {name}:{type(error).__name__}")
            else:
                self._invalidate(f"Loader ownership changed: {name}")
        return first_error

    def close(self):
        if self.closed:
            return
        if self._active:
            raise ValueError("Cannot close during original loader call")
        error = self._restore()
        self._hooks = []
        self._bindings = []
        self.closed = True
        if error is not None:
            raise error


def install_checkpoint_calls(
    endpoints=None, *, enabled=False, requirements=None, root=None, expected_sources=None
):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Loader observation requires an explicit boolean opt-in")
    return CheckpointCallCapture(endpoints, requirements, root, expected_sources)
