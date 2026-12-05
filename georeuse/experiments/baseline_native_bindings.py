"""Read-only loaded extension/export identity, not transitive backend proof."""

from __future__ import annotations

import copy
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import BuiltinFunctionType, MethodDescriptorType, ModuleType, WrapperDescriptorType

from georeuse.experiments.baseline_runtime_capture import callable_source_pins, file_pin

NATIVE_TYPES = (BuiltinFunctionType, MethodDescriptorType, WrapperDescriptorType)


def _module(value):
    if type(value) is not ModuleType:
        raise ValueError("Loaded ordinary module required")
    data = ModuleType.__getattribute__(value, "__dict__")
    name = data.get("__name__")
    if type(name) is not str or sys.modules.get(name) is not value:
        raise ValueError("Loaded module registry identity changed")
    return data


def _path(value, path, identities):
    if (
        type(path) is not tuple
        or not path
        or len(path) > 16
        or any(type(name) is not str or not name for name in path)
    ):
        raise ValueError("Explicit bounded native export path required")
    for name in path:
        if type(value) is ModuleType:
            data = ModuleType.__getattribute__(value, "__dict__")
        elif type(value) is type:
            data = type.__getattribute__(value, "__dict__")
        else:
            raise ValueError("Native path must traverse raw modules or ordinary classes")
        identities.append((value, type(value)))
        if name not in data:
            raise ValueError("Missing raw native export")
        value = data[name]
    return value


def _native_name(value, identities):
    if type(value) in NATIVE_TYPES:
        kind = type(value).__name__
        name = value.__qualname__
        if type(value) is BuiltinFunctionType:
            module = value.__module__
        else:
            cls = value.__objclass__
            module = type.__getattribute__(cls, "__module__")
            identities.append((cls, type(cls)))
    elif type(value) is type:
        constructor = type.__getattribute__(value, "__dict__").get("__new__")
        if type(constructor) is not BuiltinFunctionType:
            raise ValueError("Exported class requires a native constructor binding")
        identities.append((constructor, type(constructor)))
        kind = "extension_export_class"
        name = type.__getattribute__(value, "__qualname__")
        module = type.__getattribute__(value, "__module__")
    else:
        raise ValueError("Unsupported native export; no callable execution allowed")
    if type(name) is not str or not name or module is not None and type(module) is not str:
        raise ValueError("Unsupported native callable metadata")
    return {"kind": kind, "name": name, "module": module}


def _file(value, pins, *, extension=False):
    data = _module(value)
    filename = data.get("__file__")
    if type(filename) is not str or not Path(filename).is_absolute():
        raise ValueError("Actual loaded module file required")
    path = Path(filename).resolve()
    if extension:
        if not any(filename.endswith(suffix) for suffix in EXTENSION_SUFFIXES):
            raise ValueError("Defining image must be a native extension")
        with path.open("rb") as source:
            if source.read(4) != b"\x7fELF":
                raise ValueError("Expected loaded ELF extension")
    if str(path) not in pins:
        pins[str(path)] = file_pin(path, path.parent)
    return dict(pins[str(path)])


def _snapshot(bindings):
    if type(bindings) is not dict or not 1 <= len(bindings) <= 128:
        raise ValueError("Explicit bounded native role dictionary required")
    pins, roles, identities = {}, {}, []
    exports = set()
    for role, spec in bindings.items():
        if type(role) is not str or not role or type(spec) is not tuple or len(spec) != 4:
            raise ValueError("Role requires (export owner, attribute, defining image, raw path)")
        owner, attribute, image, path = spec
        owner_data, image_data = _module(owner), _module(image)
        if type(attribute) is not str or not attribute or attribute not in owner_data:
            raise ValueError("Missing raw loaded owner export")
        key = id(owner), attribute
        if key in exports:
            raise ValueError("Duplicate exported native endpoint")
        exports.add(key)
        value = owner_data[attribute]
        native = _path(image, path, identities)
        if value is not native:
            raise ValueError("Export is not the actual defining-image object")
        metadata = _native_name(value, identities)
        identities.extend(((owner, owner_data), (image, image_data), (value, type(value))))
        roles[role] = {
            "owner": owner_data["__name__"],
            "attribute": attribute,
            "image_module": image_data["__name__"],
            "image_export_path": list(path),
            "callable": metadata,
            "image_file": _file(image, pins, extension=True),
            "owner_file": _file(owner, pins),
        }
    sources = callable_source_pins(_snapshot, file_pin)
    sources.update({path: pin["sha256"] for path, pin in pins.items()})
    return {
        "scope": "loaded extension exports and defining-image identity only",
        "roles": roles,
        "source_pins": sources,
        "transitive_native_dependencies_verified": False,
        "loaded_weight_state_verified": False,
        "full_backend_verified": False,
        "stage1_exit_certified": False,
    }, identities


def native_binding_manifest(bindings):
    """Read-only reference discovery; no inference authorization or imports."""
    return _snapshot(bindings)[0]


class NativeBindingWitness:
    def __init__(self, bindings, expected):
        record, identities = _snapshot(bindings)
        if type(expected) is not dict or not expected or record != expected:
            raise ValueError("Independent native binding manifest mismatch before observation")
        self._bindings = dict(bindings)
        self._identities = identities
        self._record = record
        self.closed = False
        self.valid = True
        self.errors = []

    def validate(self):
        if self.closed or not self.valid:
            raise ValueError("Native binding witness is closed/invalid")
        try:
            record, identities = _snapshot(self._bindings)
            if (
                record != self._record
                or len(identities) != len(self._identities)
                or any(
                    before[0] is not after[0] or before[1] is not after[1]
                    for before, after in zip(self._identities, identities, strict=True)
                )
            ):
                raise ValueError("Loaded native export/image/registry binding changed")
        except Exception as error:
            self.valid = False
            self.errors.append(type(error).__name__)
            raise
        return copy.deepcopy(record)

    def summary(self):
        return copy.deepcopy(
            {**self._record, "closed": self.closed, "valid": self.valid, "errors": self.errors}
        )

    def close(self):
        self._bindings = None
        self._identities = None
        self.closed = True


def capture_native_bindings(bindings=None, *, enabled=False, expected=None):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Native observation requires explicit boolean opt-in")
    return NativeBindingWitness(bindings, expected)
