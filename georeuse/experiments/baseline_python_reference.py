"""Pre-initialize Python export/code bindings, never a model or native validator."""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import sys
from abc import ABCMeta
from collections import OrderedDict
from pathlib import Path
from types import CodeType, FunctionType, MethodType, ModuleType

from georeuse.experiments.baseline_generated_config import (
    generated_config_codes,
    generated_defaults,
)
from georeuse.experiments.baseline_prismatic_runtime import _class as runtime_class
from georeuse.experiments.baseline_runtime_capture import _inspect_callables, _same_bindings
from georeuse.experiments.baseline_runtime_graph import _raw


def _plain_class(cls):
    if type(cls) is not type and not (
        type(cls) is ABCMeta and ABCMeta.__getattribute__ is type.__getattribute__
    ):
        raise ValueError("Unsupported Python metaclass; observation cannot run custom lookup")


def _export(spec):
    if (
        type(spec) is not dict
        or set(spec) != {"module", "name"}
        or any(type(spec[k]) is not str or not spec[k] for k in spec)
        or any(not part.isidentifier() for part in spec["name"].split("."))
    ):
        raise ValueError("Explicit loaded module/export declaration required")
    owner = sys.modules.get(spec["module"])
    if type(owner) is not ModuleType:
        raise ValueError("Declared Python module must already be loaded")
    slots = [(sys.modules, spec["module"], owner)]
    value = owner
    for name in spec["name"].split("."):
        if type(value) is not ModuleType and not isinstance(value, type):
            raise ValueError("Only raw module/class export traversal supported")
        if isinstance(value, type):
            _plain_class(value)
        namespace = vars(value)
        if name not in namespace:
            raise ValueError("Declared raw Python export missing")
        value = namespace[name]
        slots.append((namespace, name, value))
    return value, slots


def _methods(cls):
    _plain_class(cls)
    result = {}
    for name, value in vars(cls).items():
        if isinstance(value, (staticmethod, classmethod)):
            result[name] = (value, value.__func__)
        elif type(value) is FunctionType:
            result[name] = (value, value)
        elif type(value) is property:
            for part in ("fget", "fset", "fdel"):
                function = getattr(value, part)
                if function is not None:
                    result[name + ":" + part] = (value, function)
    return result


def _origin(function):
    seen = set()
    while "__wrapped__" in vars(function):
        if id(function) in seen or len(seen) >= 16:
            raise ValueError("Declared method wrapper chain cycle/budget")
        seen.add(id(function))
        function = function.__wrapped__
        if type(function) is not FunctionType:
            raise ValueError("Declared method needs original Python function")
    code = function.__code__
    return {
        "path": str(Path(code.co_filename).resolve()),
        "firstlineno": code.co_firstlineno,
        "name": code.co_name,
    }


def _source(path, digest):
    file = Path(path)
    if (
        type(path) is not str
        or str(file.resolve()) != path
        or file.suffix != ".py"
        or type(digest) is not str
        or len(digest) != 64
    ):
        raise ValueError("Canonical independently pinned Python source required")
    before = file.stat()
    with file.open("rb") as source:
        data = source.read(8 * 1024 * 1024 + 1)
    after = file.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if (
        len(data) > 8 * 1024 * 1024
        or any(getattr(before, key) != getattr(after, key) for key in fields)
        or hashlib.sha256(data).hexdigest() != digest
    ):
        raise ValueError("Pinned Python source changed or exceeded bound")
    return data


def _codes(code):
    yield code
    for value in code.co_consts:
        if type(value) is CodeType:
            yield from _codes(value)


def _globals(functions):
    result, seen = [], set()

    def record(namespace, name, value):
        key = id(namespace), name
        if key not in seen:
            result.append((namespace, name, value))
            seen.add(key)

    def module_slots(module, names, depth):
        namespace = vars(module)
        for name in names:
            if name in namespace:
                value = namespace[name]
                record(namespace, name, value)
                if depth < 2 and type(value) is ModuleType and value is not module:
                    module_slots(value, names, depth + 1)

    for function, _ in functions:
        if type(function) is not FunctionType:
            continue
        namespace, names = function.__globals__, function.__code__.co_names
        for name in names:
            if name in namespace:
                value = namespace[name]
                record(namespace, name, value)
                if type(value) is ModuleType:
                    module_slots(value, names, 0)
    return result


def _same_or_owned(actual, expected, wrappers):
    seen = set()
    while actual is not expected:
        if type(actual) is not FunctionType or id(actual) in seen or len(seen) >= 16:
            return False
        if not any(actual is item for item in wrappers):
            return False
        seen.add(id(actual))
        actual = actual.__dict__.get("__wrapped__")
    return True


class PythonReferenceWitness:
    """Bind declared exports and compiled source code BEFORE original setup.

    References must be independently declared; this never learns an allowlist
    from initialized components. Selected global identities are not transitive
    native integrity or immutable global-data proof. Compilation never executes.
    """

    def __init__(self, reference):
        if (
            type(reference) is not dict
            or not {"schema", "classes", "endpoints", "sources"} <= set(reference)
            or not set(reference)
            <= {
                "schema",
                "classes",
                "endpoints",
                "sources",
                "instance_methods",
                "generated_dataclasses",
                "generated_model_with_generation_mixin",
            }
            or reference["schema"] != "source-declared-preinitialize-python-v1"
            or any(
                type(reference[k]) is not dict or not reference[k]
                for k in ("classes", "endpoints", "sources")
            )
            or len(reference["classes"]) > 128
            or len(reference["endpoints"]) > 128
            or len(reference["sources"]) > 512
            or sys.flags.optimize != 0
        ):
            raise ValueError("Complete bounded pre-initialize Python reference required")
        self.closed, self.valid, self.reads = False, True, 0
        self.errors = []
        self._reference = copy.deepcopy(reference)
        self.classes, self.endpoints = {}, {}
        self._slots, self._bases, self._methods = [], [], []
        self.generated_bindings = ()
        self._generated_shapes = []
        declarations = reference.get("generated_dataclasses", {})
        if (
            type(declarations) is not dict
            or len(declarations) > 16
            or not declarations.keys() <= reference["classes"].keys()
        ):
            raise ValueError("Bounded independently declared generated config classes required")
        functions, seen = [], set()
        for label, spec in reference["classes"].items():
            if type(label) is not str or not label or type(spec) is not dict:
                raise ValueError("Named declared class reference required")
            if (
                set(spec) != {"module", "name", "mro", "methods"}
                or type(spec["mro"]) is not list
                or type(spec["methods"]) is not dict
            ):
                raise ValueError("Independent exact class MRO declaration required")
            cls, slots = _export({k: spec[k] for k in ("module", "name")})
            _plain_class(cls)
            if (
                not isinstance(cls, type)
                or [base.__module__ + "." + base.__qualname__ for base in cls.__mro__]
                != spec["mro"]
            ):
                raise ValueError("Independent class/MRO declaration differs")
            self.classes[label] = cls
            self._slots.extend(slots)
            generated = {}
            if label in declarations:
                declaration = declarations[label]
                if (
                    type(declaration) is not dict
                    or set(declaration) != {"class_source", "generator_source"}
                    or cls.__bases__ != (object,)
                ):
                    raise ValueError("Explicit source/generator config binding required")
                path, generator_path = declaration["class_source"], declaration["generator_source"]

                def source_reader(p):
                    return _source(p, reference["sources"].get(p))

                source = source_reader(path)
                if (
                    str(Path(vars(sys.modules[cls.__module__]).get("__file__", "")).resolve())
                    != path
                    or spec["name"] != cls.__name__
                ):
                    raise ValueError("Generated config original module/source differs")
                fields, expected_codes = generated_config_codes(
                    source, generator_path, cls.__name__, source_reader, _codes
                )
                methods = _methods(cls)
                if methods.keys() != expected_codes.keys():
                    raise ValueError("All original generated config methods required")
                defaults = generated_defaults(cls, fields, source)
                for name, (_, function) in methods.items():
                    original = function.__dict__.get("__wrapped__", function)
                    if (
                        type(original) is not FunctionType
                        or original.__code__ != expected_codes[name]
                        or original.__globals__ is not vars(sys.modules[cls.__module__])
                    ):
                        raise ValueError("Independent generated config code/namespace differs")
                    generated[name] = original
                    self.generated_bindings += (
                        (
                            original,
                            original.__code__,
                            original.__globals__,
                            original.__defaults__,
                            original.__kwdefaults__,
                            tuple((p, reference["sources"][p]) for p in (path, generator_path)),
                        ),
                    )
                self._generated_shapes.append((cls, fields, source, defaults))
                functions.extend((generated_config_codes, generated_defaults))
                functions.extend(
                    vars(sys.modules["dataclasses"])[name]
                    for name in (
                        "_create_fn",
                        "_field_assign",
                        "_field_init",
                        "_init_param",
                        "_init_fn",
                        "_repr_fn",
                        "_recursive_repr",
                        "_cmp_fn",
                        "_tuple_str",
                    )
                )
            if set(spec["methods"]) != {
                base.__module__ + "." + base.__qualname__
                for base in cls.__mro__
                if base is not object
            }:
                raise ValueError("All independently declared MRO method origins required")
            for base in cls.__mro__:
                if base is object:
                    continue
                methods = _methods(base)
                origins = {
                    name: (
                        {"generated": name}
                        if base is cls and name in generated
                        else _origin(pair[1])
                    )
                    for name, pair in methods.items()
                }
                expected = spec["methods"][base.__module__ + "." + base.__qualname__]
                if type(expected) is not dict or expected != origins:
                    raise ValueError("Independent class method source origins differ")
                if id(base) in seen:
                    continue
                seen.add(id(base))
                self._bases.append((base, base.__bases__, base.__mro__))
                self._methods.append((base, methods))
                functions.append(base)
                functions.extend(pair[1] for pair in methods.values())
        for label, spec in reference["endpoints"].items():
            if type(spec) is not dict or set(spec) != {"module", "name", "origin"}:
                raise ValueError("Independent original endpoint source origin required")
            function, slots = _export({k: spec[k] for k in ("module", "name")})
            if type(label) is not str or not label or type(function) is not FunctionType:
                raise ValueError("Named original Python endpoint required")
            if _origin(function) != spec["origin"]:
                raise ValueError("Independent original endpoint source origin differs")
            self.endpoints[label] = function
            self._slots.extend(slots)
            functions.append(function)
        initial = _inspect_callables(functions, generated_bindings=self.generated_bindings)[1]
        functions.extend(value for _, _, value in _globals(initial) if type(value) is FunctionType)
        self._functions = tuple(functions)
        self._pins, self._bindings = _inspect_callables(
            self._functions, generated_bindings=self.generated_bindings
        )
        if any(reference["sources"].get(path) != sha for path, sha in self._pins.items()):
            missing = [p for p, h in self._pins.items() if reference["sources"].get(p) != h]
            raise ValueError(f"Actual Python source absent from independent declaration: {missing}")
        compiled, total = {}, 0
        for path, sha in self._pins.items():
            data = _source(path, sha)
            total += len(data)
            if total > 64 * 1024 * 1024:
                raise ValueError("Python source compilation budget exceeded")
            compiled[path] = tuple(
                _codes(compile(data, path, "exec", dont_inherit=True, optimize=0))
            )
        if len(self._bindings) > 20000:
            raise ValueError("Python callable binding budget exceeded")
        self._defaults = []
        for function, code in self._bindings:
            if type(function) is FunctionType:
                if any(function is record[0] for record in self.generated_bindings):
                    self._defaults.append(
                        (function, function.__defaults__, function.__kwdefaults__)
                    )
                    continue
                path = str(Path(code.co_filename).resolve())
                if path not in compiled or not any(code == item for item in compiled[path]):
                    raise ValueError("Loaded Python code differs from independently pinned source")
                namespace = function.__globals__
                module = sys.modules.get(namespace.get("__name__"))
                if (
                    type(module) is not ModuleType
                    or vars(module) is not namespace
                    or str(Path(namespace.get("__file__", "")).resolve()) != path
                ):
                    raise ValueError("Loaded Python function global namespace/source differs")
                self._defaults.append((function, function.__defaults__, function.__kwdefaults__))
        self._global_slots = _globals(self._bindings)
        self._declared_classes = tuple(self.classes.items())
        self._declared_endpoints = tuple(self.endpoints.items())
        self._generated_records = self.generated_bindings
        self._instance_specs = self._prepare_instances(self._reference.get("instance_methods", {}))
        self._instance_bindings = {}
        self._model_generation = None
        self._generated_model_class = None
        generated = reference.get("generated_model_with_generation_mixin", False)
        if type(generated) is not bool:
            raise ValueError("Explicit generated-model declaration required")
        if generated:
            if (
                not {"model", "generation_mixin"} <= self.classes.keys()
                or "generation_mixin_factory" not in self.endpoints
            ):
                raise ValueError("Generated model needs independently declared base, mixin and factory")
            self._model_generation = (
                self.classes["model"], self.classes["generation_mixin"],
                self.endpoints["generation_mixin_factory"],
            )
        self.validate()

    def _prepare_instances(self, declarations):
        if type(declarations) is not dict or len(declarations) > 128:
            raise ValueError("Bounded independent instance method declarations required")
        prepared = {}
        for label, specs in declarations.items():
            if label not in self.classes or type(specs) is not dict or not specs:
                raise ValueError("Instance methods require declared original class")
            prepared[label] = {}
            for name, spec in specs.items():
                if name != "forward" or type(spec) is not dict:
                    raise ValueError(
                        "Only explicitly declared original forward overrides supported"
                    )
                if spec.get("kind") == "bound-endpoint":
                    if set(spec) != {"kind", "endpoint"}:
                        raise ValueError("Exact bound endpoint declaration required")
                    endpoint = self.endpoints.get(spec["endpoint"])
                    if endpoint is None:
                        raise ValueError("Instance endpoint absent from independent reference")
                    prepared[label][name] = (spec, endpoint, None)
                elif spec.get("kind") == "partial-factory":
                    if (
                        set(spec) != {"kind", "endpoint", "origin", "role", "indices"}
                        or spec["role"] not in self.classes
                        or self.classes[spec["role"]] is not self.classes[label]
                        or type(spec["indices"]) is not list
                        or not spec["indices"]
                        or len(spec["indices"]) > 32
                        or any(type(i) is not int or not 0 <= i < 128 for i in spec["indices"])
                        or len(set(spec["indices"])) != len(spec["indices"])
                    ):
                        raise ValueError("Independent factory role/layer selection required")
                    factory = self.endpoints.get(spec["endpoint"])
                    if factory is None:
                        raise ValueError("Original factory endpoint declaration missing")
                    codes = [
                        code
                        for code in _codes(factory.__code__)
                        if {
                            "path": str(Path(code.co_filename).resolve()),
                            "firstlineno": code.co_firstlineno,
                            "name": code.co_name,
                        }
                        == spec["origin"]
                    ]
                    if len(codes) != 1 or codes[0] is factory.__code__:
                        raise ValueError("Independent nested factory code origin differs")
                    if codes[0].co_freevars != ("fn",):
                        raise ValueError("Original one-cell fn factory closure required")
                    prepared[label][name] = (spec, factory, codes[0])
                else:
                    raise ValueError("Unsupported independently declared instance method kind")
        return prepared

    def _instance_methods(self, owner, roles, declared_class):
        data = _raw(owner)
        actual = {
            name
            for name in ("forward", "predict_action", "__call__", "get_intermediate_layers")
            if name in data
        }
        candidates = [
            specs
            for label, specs in self._instance_specs.items()
            if declared_class is self.classes[label]
            and all(
                spec[0].get("role") is None or roles.get(spec[0]["role"]) is owner
                for spec in specs.values()
            )
        ]
        if len(candidates) > 1:
            raise ValueError("Ambiguous independent instance method declaration")
        expected = candidates[0] if candidates else {}
        if actual != expected.keys():
            raise ValueError("Instance-installed Python methods need independent factory reference")
        for name, (spec, endpoint, code) in expected.items():
            function = data[name]
            if spec["kind"] == "bound-endpoint":
                if (
                    type(function) is not MethodType
                    or function.__self__ is not owner
                    or function.__func__ is not endpoint
                ):
                    raise ValueError("Original bound instance endpoint/owner differs")
                binding = (owner, function, endpoint)
            else:
                if (
                    type(function) is not FunctionType
                    or function.__code__ != code
                    or function.__code__.co_filename != code.co_filename
                    or function.__code__.co_firstlineno != code.co_firstlineno
                    or function.__globals__ is not endpoint.__globals__
                    or function.__builtins__ is not endpoint.__builtins__
                    or function.__defaults__ is not None
                    or function.__kwdefaults__ is not None
                    or vars(function)
                    or not function.__closure__
                    or len(function.__closure__) != 1
                ):
                    raise ValueError("Independent factory code/namespace/closure differs")
                partial = function.__closure__[0].cell_contents
                method = inspect.getattr_static(type(owner), "get_intermediate_layers", None)
                if (
                    type(partial) is not functools.partial
                    or type(partial.func) is not MethodType
                    or partial.func.__self__ is not owner
                    or partial.func.__func__ is not method
                    or partial.args
                    or type(partial.keywords) is not dict
                    or partial.keywords.keys() != {"n"}
                    or type(partial.keywords["n"]) is not set
                    or any(type(i) is not int for i in partial.keywords["n"])
                    or partial.keywords["n"] != set(spec["indices"])
                    or vars(partial)
                ):
                    raise ValueError("Independent factory partial method/owner/selection differs")
                binding = (
                    owner,
                    function,
                    function.__code__,
                    function.__closure__[0],
                    partial,
                    partial.func,
                    method,
                )
            key = id(owner), name
            previous = self._instance_bindings.get(key)
            if previous is not None and (
                len(previous) != len(binding)
                or any(a is not b for a, b in zip(previous, binding, strict=True))
            ):
                raise ValueError("Observed original instance method binding changed")
            self._instance_bindings[key] = binding

    def validate(self, roles=None, *, owned_wrappers=()):
        if self.closed or not self.valid:
            raise ValueError("Pre-initialize Python witness closed/invalid")
        try:
            if self.generated_bindings is not self._generated_records:
                raise ValueError("Generated source binding book identity changed")
            if any(
                any(type(k) is not str for k in mapping)
                or tuple(mapping) != tuple(k for k, _ in declared)
                or any(mapping[k] is not value for k, value in declared)
                for mapping, declared in (
                    (self.classes, self._declared_classes),
                    (self.endpoints, self._declared_endpoints),
                )
            ):
                raise ValueError("Declared Python object book identity changed")
            if type(owned_wrappers) is not tuple or any(
                type(item) is not FunctionType for item in owned_wrappers
            ):
                raise ValueError("Explicit concrete owned Python wrappers required")
            for namespace, name, value in (*self._slots, *self._global_slots):
                if not _same_or_owned(namespace.get(name), value, owned_wrappers):
                    raise ValueError("Pre-initialize Python export/global binding changed")
            for cls, bases, mro in self._bases:
                _plain_class(cls)
                if any(
                    len(actual) != len(expected)
                    or any(a is not b for a, b in zip(actual, expected, strict=True))
                    for actual, expected in ((cls.__bases__, bases), (cls.__mro__, mro))
                ):
                    raise ValueError("Pre-initialize Python class MRO changed")
            for cls, methods in self._methods:
                actual = _methods(cls)
                if actual.keys() != methods.keys() or any(
                    actual[name][0] is not pair[0] or actual[name][1] is not pair[1]
                    for name, pair in methods.items()
                ):
                    raise ValueError("Pre-initialize Python class method binding changed")
            pins, bindings = _inspect_callables(
                self._functions, generated_bindings=self.generated_bindings
            )
            if pins != self._pins or not _same_bindings(self._bindings, bindings):
                raise ValueError("Pre-initialize Python source/callable/code changed")
            if any(
                function.__defaults__ is not defaults or function.__kwdefaults__ is not kw
                for function, defaults, kw in self._defaults
            ):
                raise ValueError("Pre-initialize Python function default binding changed")
            for cls, fields, source, defaults in self._generated_shapes:
                actual = generated_defaults(cls, fields, source)
                if any(a is not b for a, b in zip(actual, defaults, strict=True)):
                    raise ValueError("Generated class default identities changed")
            if roles is not None:
                self._roles(roles)
            self.reads += 1
            return dict(self._pins)
        except BaseException as error:
            self.valid = False
            self.errors.append(type(error).__name__)
            raise

    def _roles(self, roles):
        if type(roles) is not dict or not roles or not roles.keys() <= self.classes.keys():
            raise ValueError("All actual Python roles require independent class declarations")
        allowed, seen = tuple(self.classes.values()), set()

        def visit(value, depth=0, *, generated_base=None):
            if id(value) in seen:
                return
            declared_class = type(value) if generated_base is None else generated_base
            if depth > 128 or len(seen) >= 10000 or not any(declared_class is cls for cls in allowed):
                raise ValueError("Registered Python class absent from pre-initialize declaration")
            seen.add(id(value))
            data = _raw(value)
            self._instance_methods(value, roles, declared_class)
            children = data.get("_modules", {})
            if type(children) not in (dict, OrderedDict):
                raise ValueError("Unsupported raw registered Python children")
            for child in children.values():
                if child is not None:
                    visit(child, depth + 1)

        for role, value in roles.items():
            if role == "model" and self._model_generation is not None:
                base, mixin, factory = self._model_generation
                generated_class = type(value)
                _plain_class(generated_class)
                if (
                    generated_class.__bases__ != (base, mixin)
                    or runtime_class(value, base.__qualname__, generated_mixin=True) is not factory
                    or (
                        self._generated_model_class is not None
                        and self._generated_model_class is not generated_class
                    )
                ):
                    raise ValueError("Generated model class differs from independently bound factory/base")
                visit(value, generated_base=base)
                self._generated_model_class = generated_class
                continue
            if type(value) is not self.classes[role]:
                raise ValueError("Actual role class differs from pre-initialize export")
            visit(value)

    def summary(self):
        return {
            "scope": "declared pre-initialize Python exports/code/global identities only",
            "closed": self.closed,
            "valid": self.valid,
            "reads": self.reads,
            "declared_classes": len(self._declared_classes),
            "declared_endpoints": len(self._declared_endpoints),
            "compiled_source_files": len(self._pins),
            "declared_instance_classes": len(self._instance_specs),
            "observed_instance_methods": len(self._instance_bindings),
            "generated_config_methods": len(self.generated_bindings),
            "generated_model_class_verified": self._generated_model_class is not None and self.valid,
            "generated_annotations_semantically_verified": False,
            "errors": list(self.errors),
            "native_integrity_verified": False,
            "global_data_integrity_verified": False,
            "policy_consumption_verified": False,
            "gpu_launch_authorized": False,
            "stage1_exit_certified": False,
        }

    def close(self):
        self._slots = self._global_slots = self._bindings = self._bases = self._methods = ()
        self._defaults = self._functions = ()
        self._instance_specs.clear()
        self._instance_bindings.clear()
        self._generated_shapes.clear()
        self.generated_bindings = ()
        self._generated_records = ()
        self._model_generation = None
        self._generated_model_class = None
        self.classes.clear()
        self.endpoints.clear()
        self.closed = True


def capture_python_reference(reference=None, *, enabled=False):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Pre-initialize Python observation requires explicit boolean opt-in")
    return PythonReferenceWitness(reference)
