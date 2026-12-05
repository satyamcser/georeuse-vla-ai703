"""Read-only Python runtime witnesses, not checkpoint or backend certification."""

from __future__ import annotations

import copy
import functools
import inspect
import json
import math
from collections import OrderedDict
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType

from georeuse.experiments.baseline_runtime_capture import (
    _inspect_callables,
    _same_bindings,
    file_pin,
)

METHODS = ("forward", "predict_action", "__call__", "get_intermediate_layers")
HOOKS = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks_always_called",
)


def _raw(value):
    descriptor = inspect.getattr_static(type(value), "__dict__", None)
    if not isinstance(descriptor, (GetSetDescriptorType, MemberDescriptorType)):
        raise ValueError("Runtime object must have an ordinary instance dictionary")
    result = object.__getattribute__(value, "__dict__")
    if type(result) is not dict:
        raise ValueError("Unsupported instance dictionary")
    return result


def _field(value, path, bindings):
    if type(path) is not tuple or not path or any(type(p) is not str or not p for p in path):
        raise ValueError("Explicit nonempty attribute path required")
    for name in path:
        bindings.append((value, type(value)))
        data = _raw(value)
        if name not in data:
            raise ValueError(f"Missing raw runtime field: {name}")
        value = data[name]
    return value


def _literal(value, budget, active=None, depth=0):
    """Bounded metadata only: never stringify tensors or invoke serializers."""
    budget["nodes"] -= 1
    if depth > 32 or budget["nodes"] < 0:
        raise ValueError("Runtime metadata depth exceeded")
    if value is None or type(value) in (str, bool, int):
        if type(value) is int and value.bit_length() > 256:
            raise ValueError("Runtime metadata integer too large")
        if type(value) is str and len(value) > 65536:
            raise ValueError("Runtime metadata string too large")
        if type(value) is str:
            budget["bytes"] -= len(value.encode("utf-8"))
            if budget["bytes"] < 0:
                raise ValueError("Runtime metadata byte budget exceeded")
        return {"scalar_type": type(value).__name__, "value": value}
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Nonfinite runtime metadata")
        return {"scalar_type": "float", "value": value.hex()}
    if type(value) not in (dict, list, tuple, set, frozenset):
        raise ValueError("Unsupported runtime metadata; explicit scalar fields required")
    active = set() if active is None else active
    if id(value) in active or len(value) > 4096:
        raise ValueError("Cyclic or oversized runtime metadata")
    active.add(id(value))
    try:
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError("Runtime metadata keys must be strings")
            for key in value:
                if len(key) > 65536:
                    raise ValueError("Runtime metadata key too large")
                budget["bytes"] -= len(key.encode("utf-8"))
            if budget["bytes"] < 0:
                raise ValueError("Runtime metadata key byte budget exceeded")
            return {
                "mapping_type": "dict",
                "items": {
                    key: _literal(item, budget, active, depth + 1)
                    for key, item in sorted(value.items())
                },
            }
        items = [_literal(item, budget, active, depth + 1) for item in value]
        if type(value) in (set, frozenset):
            items.sort(key=lambda item: json.dumps(item, sort_keys=True))
        return {
            "sequence_type": type(value).__name__,
            "items": items,
        }
    finally:
        active.remove(id(value))


def _mapping(value, label):
    if type(value) is not dict or any(type(key) is not str or not key for key in value):
        raise ValueError(f"Explicit role dictionary required: {label}")


def _snapshot(roots, attachments, configurations, libraries, max_nodes, generated_bindings=()):
    for label, value in (
        ("roots", roots),
        ("attachments", attachments),
        ("configurations", configurations),
        ("libraries", libraries),
    ):
        _mapping(value, label)
    if (
        not roots
        or all(value is None for value in roots.values())
        or type(max_nodes) is not int
        or not 1 <= max_nodes <= 10000
    ):
        raise ValueError("Nonempty roots and bounded node budget required")
    functions = [_snapshot, _inspect_callables, file_pin]
    bindings, nodes, aliases, seen, active = [], {}, {}, {}, set()

    def visit(path, value, depth=0):
        if len(nodes) + len(aliases) >= max_nodes or depth > 128:
            raise ValueError("Registered runtime graph budget exceeded")
        if value is None:
            nodes[path] = None
            return
        marker = id(value)
        if marker in active:
            raise ValueError("Cyclic registered module graph")
        if marker in seen:
            aliases[path] = seen[marker]
            return
        seen[marker] = path
        active.add(marker)
        cls = type(value)
        bindings.append((value, cls))
        functions.extend(base for base in cls.__mro__ if base is not object)
        methods = []
        for name in METHODS:
            function = inspect.getattr_static(value, name, None)
            if function is None:
                continue
            if isinstance(function, (staticmethod, classmethod)):
                function = function.__func__
            if not callable(function):
                raise ValueError(f"Unsupported method descriptor: {path}.{name}")
            methods.append(name)
            functions.append(function)
        data = _raw(value)
        for name in HOOKS:
            if name in data and (type(data[name]) not in (dict, OrderedDict) or data[name]):
                raise ValueError(f"Unaccounted module hooks: {path}.{name}")
        if data.get("_compiled_call_impl") is not None:
            raise ValueError("Unaccounted compiled module callable")
        children = data.get("_modules", {})
        if type(children) not in (dict, OrderedDict):
            raise ValueError("Unsupported registered module mapping")
        if any(type(name) is not str or not name or "." in name for name in children):
            raise ValueError("Unsupported registered module name")
        if "_modules" in data:
            bindings.append((children, type(children)))
        nodes[path] = {
            "module": cls.__module__,
            "class": cls.__qualname__,
            "methods": methods,
            "children": list(children),
        }
        for name, child in children.items():
            visit(f"{path}.{name}", child, depth + 1)
        active.remove(marker)

    for role, value in roots.items():
        visit(f"root:{role}", value)
    for role, spec in attachments.items():
        if type(spec) is not tuple or len(spec) != 2:
            raise ValueError("Attachment requires (owner, raw attribute path)")
        owner, path = spec
        bindings.append((owner, type(owner)))
        visit(f"attachment:{role}", _field(owner, path, bindings))
    configs = {}
    budget = {"nodes": 4096, "bytes": 2 * 1024 * 1024}
    for role, spec in configurations.items():
        if type(spec) is not tuple or len(spec) != 2:
            raise ValueError("Configuration requires (owner, raw attribute paths)")
        owner, paths = spec
        if type(paths) is not tuple or not paths or len(paths) > 256:
            raise ValueError("Explicit bounded configuration paths required")
        if len(set(paths)) != len(paths):
            raise ValueError("Duplicate configuration path")
        bindings.append((owner, type(owner)))
        configs[role] = [
            {"path": list(path), "value": _literal(_field(owner, path, bindings), budget)}
            for path in paths
        ]
    for role, function in libraries.items():
        if not callable(function):
            raise ValueError(f"Explicit loaded library callable required: {role}")
        functions.append(function)
    pins, callable_bindings = _inspect_callables(functions, generated_bindings=generated_bindings)
    wrapper_data = []
    for function, _ in callable_bindings:
        if isinstance(function, functools.partial):
            wrapper_data.append(
                {
                    "partial_args": [
                        {"callable": True} if callable(item) else _literal(item, budget)
                        for item in function.args
                    ],
                    "partial_keywords": {
                        name: {"callable": True} if callable(item) else _literal(item, budget)
                        for name, item in sorted((function.keywords or {}).items())
                    },
                }
            )
        elif isinstance(function, FunctionType) and function.__closure__:
            wrapper_data.append(
                {
                    "closure_data": [
                        {"callable": True}
                        if callable(cell.cell_contents)
                        else _literal(cell.cell_contents, budget)
                        for cell in function.__closure__
                    ],
                }
            )
    bindings.extend(callable_bindings)
    return {
        "scope": "registered_python_graph_and_explicit_fields_only",
        "nodes": nodes,
        "aliases": aliases,
        "configurations": configs,
        "library_roles": sorted(libraries),
        "wrapper_data": wrapper_data,
        "source_pins": pins,
        "checkpoint_consumption_verified": False,
        "full_backend_verified": False,
        "stage1_exit_certified": False,
    }, bindings


class RuntimeGraphWitness:
    """Private identity witness; no hooks, model methods or cache enumeration."""

    def __init__(
        self, roots, attachments, configurations, libraries, max_nodes, generated_bindings=()
    ):
        self._inputs = (
            roots,
            attachments,
            configurations,
            libraries,
            max_nodes,
            generated_bindings,
        )
        self._record, self._bindings = _snapshot(*self._inputs)
        self.closed = False
        self.valid = True
        self.errors = []

    def validate(self):
        if self.closed or not self.valid:
            raise ValueError("Runtime graph witness is closed or invalid")
        try:
            current, bindings = _snapshot(*self._inputs)
            if current != self._record or not _same_bindings(self._bindings, bindings):
                raise ValueError("Observed runtime graph/source/config binding changed")
        except Exception as error:
            self.valid = False
            self.errors.append(type(error).__name__)
            raise
        return copy.deepcopy(current)

    def summary(self):
        return copy.deepcopy(
            {**self._record, "closed": self.closed, "valid": self.valid, "errors": self.errors}
        )

    def close(self):
        self._inputs = None
        self._bindings = None
        self.closed = True


def capture_runtime_graph(
    roots=None,
    *,
    enabled=False,
    attachments=None,
    configurations=None,
    libraries=None,
    max_nodes=10000,
    generated_bindings=(),
):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Graph observation requires an explicit boolean opt-in")
    return RuntimeGraphWitness(
        roots,
        {} if attachments is None else attachments,
        {} if configurations is None else configurations,
        {} if libraries is None else libraries,
        max_nodes,
        generated_bindings,
    )
