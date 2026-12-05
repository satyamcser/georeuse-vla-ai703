"""Opt-in initialization provenance; no model imports or execution hooks."""

from __future__ import annotations

import copy
import functools
import inspect
from pathlib import Path
from types import FunctionType, MethodType

from analysis.stage1_baseline_input_audit import file_pin

COMPONENTS = ("model", "action_head", "proprio_projector", "noisy_action_projector", "processor")
METHODS = ("forward", "predict_action", "__call__")


def _inspect_callables(objects, *, generated_bindings=()):
    """Follow Python wrappers, callable closure cells and partial-bound methods.

    This identifies source files, not captured data values or all transitive
    global dependencies. It never invokes a callable or imports its library.
    """
    pins, active, visited, bindings = {}, set(), set(), []
    if type(generated_bindings) is not tuple:
        raise ValueError("Explicit immutable generated callable bindings required")
    for record in generated_bindings:
        if (
            type(record) is not tuple
            or len(record) != 6
            or type(record[0]) is not FunctionType
            or record[0].__code__ is not record[1]
            or record[1].co_filename != "<string>"
            or record[0].__globals__ is not record[2]
            or record[0].__defaults__ is not record[3]
            or record[0].__kwdefaults__ is not record[4]
            or type(record[5]) is not tuple
            or not record[5]
        ):
            raise ValueError("Generated callable code/namespace/default identity changed")

    def pin(value):
        if type(value) is FunctionType and value.__code__.co_filename == "<string>":
            selected = [record for record in generated_bindings if record[0] is value]
            if len(selected) != 1:
                raise ValueError("Generated callable needs independently validated source binding")
            for path, sha in selected[0][5]:
                if file_pin(Path(path), Path(path).parent)["sha256"] != sha:
                    raise ValueError("Generated callable source changed")
                if path in pins and pins[path] != sha:
                    raise ValueError("Conflicting generated callable source binding")
                pins[path] = sha
            return
        source = inspect.getsourcefile(value)
        if source is None:
            raise ValueError("Python source required for runtime provenance")
        path = Path(source).resolve()
        if str(path) not in pins:
            pins[str(path)] = file_pin(path, path.parent)["sha256"]

    def visit(value):
        marker = id(value)
        if marker in active:
            raise ValueError("Cyclic runtime callable graph")
        if marker in visited:
            return
        active.add(marker)
        bindings.append((value, value.__code__ if isinstance(value, FunctionType) else None))
        try:
            if isinstance(value, functools.partial):
                visit(value.func)
                for item in (*value.args, *(value.keywords or {}).values()):
                    if callable(item):
                        visit(item)
            elif isinstance(value, MethodType):
                pin(value.__self__ if isinstance(value.__self__, type) else type(value.__self__))
                visit(value.__func__)
            elif isinstance(value, FunctionType):
                pin(value)
                wrapped = getattr(value, "__wrapped__", None)
                if wrapped is not None:
                    visit(wrapped)
                for cell in value.__closure__ or ():
                    try:
                        item = cell.cell_contents
                    except ValueError as error:
                        raise ValueError("Empty callable closure cell") from error
                    if callable(item):
                        visit(item)
            elif isinstance(value, type):
                pin(value)
            else:
                raise ValueError("Unsupported runtime callable object")
        finally:
            active.remove(marker)
        visited.add(marker)

    for value in objects:
        visit(value)
    return pins, bindings


def callable_source_pins(*objects):
    return _inspect_callables(objects)[0]


def _same_bindings(left, right):
    return len(left) == len(right) and all(
        a[0] is b[0] and a[1] is b[1] for a, b in zip(left, right, strict=True)
    )


def initialization_source_pins(upstream):
    return callable_source_pins(upstream.initialize_model, initialization_source_pins, file_pin)


def initialized_component_sources(values):
    """Pin actual returned root classes/methods, not a full backend manifest."""
    if type(values) is not tuple or len(values) != len(COMPONENTS):
        raise ValueError("Expected original five-component initialization tuple")
    if values[0] is None or values[4] is None:
        raise ValueError("Model and processor must be present")
    roles, pins = {}, {}
    for role, value in zip(COMPONENTS, values, strict=True):
        if value is None:
            roles[role] = None
            continue
        cls = type(value)
        functions = [cls]
        methods = []
        for name in METHODS:
            function = inspect.getattr_static(value, name, None)
            if function is None:
                continue
            if isinstance(function, (staticmethod, classmethod)):
                function = function.__func__
            if not callable(function):
                raise ValueError("Unsupported runtime method descriptor")
            methods.append(name)
            functions.append(function)
        sources = callable_source_pins(*functions)
        pins.update(sources)
        roles[role] = {
            "module": cls.__module__,
            "class": cls.__qualname__,
            "methods": methods,
            "source_paths": sorted(sources),
        }
    return {"roles": roles, "source_pins": pins, "scope": "initialized_component_roots_only"}


def _component_bindings(values):
    bindings = []
    for value in values:
        if value is None:
            continue
        bindings.append((value, type(value)))
        objects = [type(value)]
        for name in METHODS:
            function = inspect.getattr_static(value, name, None)
            if function is not None:
                if isinstance(function, (staticmethod, classmethod)):
                    function = function.__func__
                objects.append(function)
        bindings.extend(_inspect_callables(objects)[1])
    return bindings


class BaselineRuntimeCapture:
    """Retain original setup objects; diagnostic failures preserve setup results.

    Call sources() before installing query hooks. A valid capture proves only
    returned root source identity, not checkpoint consumption or backend safety.
    """

    def __init__(self, upstream, expected_sources):
        actual = initialization_source_pins(upstream)
        if not expected_sources or actual != expected_sources:
            raise ValueError("Initialization sources changed before observation")
        original = upstream.initialize_model
        if getattr(original, "_georeuse_baseline_runtime", False):
            raise ValueError("Initialization observer already installed")
        self._upstream = upstream
        self._original = original
        self._source_pins = actual
        self._initial_bindings = _inspect_callables((original,))[1]
        self._components = None
        self._cfg = None
        self._record = None
        self._bindings = None
        self._active = 0
        self.calls = 0
        self.closed = False
        self.valid = True
        self.errors = []

        @functools.wraps(original)
        def observed(*args, **kwargs):
            if self.closed:
                return original(*args, **kwargs)
            self.calls += 1
            if self.calls != 1:
                self._invalidate("Repeated initialization")
            self._active += 1
            try:
                values = original(*args, **kwargs)
            except BaseException:
                self._invalidate("Original initialization failed")
                raise
            finally:
                self._active -= 1
            if self.calls == 1:
                self._components = values
                try:
                    if getattr(self._upstream, "initialize_model", None) is not self._wrapper:
                        raise ValueError("Initialization callable ownership changed")
                    if initialization_source_pins(self._upstream) != self._source_pins:
                        raise ValueError("Initialization callable ownership/source changed")
                    bound = inspect.signature(original).bind(*args, **kwargs)
                    bound.apply_defaults()
                    self._cfg = bound.arguments["cfg"]
                    self._record = initialized_component_sources(values)
                    self._bindings = _component_bindings(values)
                except Exception as error:  # noqa: BLE001 - Never replace original setup results.
                    self._invalidate(f"Runtime capture failed: {type(error).__name__}")
            return values

        observed._georeuse_baseline_runtime = True
        self._wrapper = observed
        try:
            upstream.initialize_model = observed
        except BaseException:
            if getattr(upstream, "initialize_model", None) is observed:
                upstream.initialize_model = original
            raise

    def _invalidate(self, message):
        self.valid = False
        self.errors.append(message)

    def sources(self):
        if self.closed or not self.valid or self.calls != 1 or self._record is None:
            raise ValueError("No valid initialized runtime capture")
        if getattr(self._upstream, "initialize_model", None) is not self._wrapper:
            self._invalidate("Initialization hook ownership changed")
            raise ValueError(self.errors[-1])
        try:
            return self._revalidate_sources()
        except Exception as error:
            if self.valid:
                self._invalidate(f"Runtime revalidation failed: {type(error).__name__}")
            raise

    def _revalidate_sources(self):
        if initialization_source_pins(self._upstream) != self._source_pins:
            self._invalidate("Initialization source files changed")
            raise ValueError(self.errors[-1])
        if not _same_bindings(self._initial_bindings, _inspect_callables((self._original,))[1]):
            self._invalidate("Initialization callable/code identity changed")
            raise ValueError(self.errors[-1])
        if not _same_bindings(self._bindings, _component_bindings(self._components)):
            self._invalidate("Initialized root callable/code identity changed")
            raise ValueError(self.errors[-1])
        current = initialized_component_sources(self._components)
        if current != self._record:
            self._invalidate("Initialized root sources changed")
            raise ValueError(self.errors[-1])
        return dict(current["source_pins"])

    def summary(self):
        return copy.deepcopy(
            {
                "calls": self.calls,
                "closed": self.closed,
                "valid": self.valid,
                "errors": self.errors,
                "initialization_source_pins": self._source_pins,
                "components": self._record,
                "checkpoint_consumption_verified": False,
                "full_backend_verified": False,
                "stage1_exit_certified": False,
            }
        )

    def initialized(self):
        """Return original setup references only after provenance revalidation."""
        self.sources()
        return self._components, self._cfg

    def close(self):
        if self.closed:
            return
        if self._active:
            raise ValueError("Cannot close during original initialization")
        if getattr(self._upstream, "initialize_model", None) is self._wrapper:
            self._upstream.initialize_model = self._original
        else:
            self._invalidate("Initialization hook ownership changed")
        self._components = None
        self._cfg = None
        self._bindings = None
        self._initial_bindings = None
        self.closed = True


def install_baseline_runtime_capture(upstream=None, *, enabled=False, expected_sources=None):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Runtime observation requires an explicit boolean opt-in")
    return BaselineRuntimeCapture(upstream, expected_sources)
