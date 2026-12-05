"""Explicit source-derived default dataclass code, without executing generated text."""

from __future__ import annotations

import ast
import sys
from enum import EnumMeta
from pathlib import Path
from types import FunctionType, ModuleType


def generated_config_codes(class_source, generator_source, class_name, source_reader, codes):
    """Support only the audited default, nonfrozen, all-default field shape."""
    if type(class_name) is not str or not class_name.isidentifier():
        raise ValueError("Explicit top-level generated config class required")
    tree = ast.parse(class_source)
    matches = [n for n in tree.body if type(n) is ast.ClassDef and n.name == class_name]
    if len(matches) != 1:
        raise ValueError("Independent source config class missing")
    node = matches[0]
    if (
        node.bases
        or node.keywords
        or len(node.decorator_list) != 1
        or type(node.decorator_list[0]) is not ast.Name
        or node.decorator_list[0].id != "dataclass"
    ):
        raise ValueError("Only explicit default dataclass generation supported")
    fields = [n for n in node.body if type(n) is ast.AnnAssign]
    if (
        not fields
        or len(fields) > 128
        or len(fields) != len(node.body)
        or any(type(n.target) is not ast.Name or n.value is None for n in fields)
    ):
        raise ValueError("Simple nonempty all-default generated fields required")
    names = [n.target.id for n in fields]
    if len(set(names)) != len(names) or "self" in names:
        raise ValueError("Independent generated field names differ")
    module = sys.modules.get("dataclasses")
    if (
        type(module) is not ModuleType
        or str(Path(vars(module).get("__file__", "")).resolve()) != generator_source
    ):
        raise ValueError("Actual loaded dataclass generator source differs")
    generator = source_reader(generator_source)
    compiled = tuple(
        codes(compile(generator, generator_source, "exec", dont_inherit=True, optimize=0))
    )
    generator_tree = ast.parse(generator)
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
    ):
        function = vars(module).get(name)
        declarations = [
            node
            for node in generator_tree.body
            if type(node) is ast.FunctionDef and node.name == name
        ]
        if (
            type(function) is not FunctionType
            or function.__globals__ is not vars(module)
            or function.__code__.co_filename != generator_source
            or len(declarations) != 1
            or function.__code__.co_name != name
            or function.__code__.co_firstlineno != declarations[0].lineno
            or not any(function.__code__ == code for code in compiled)
        ):
            raise ValueError("Pinned loaded dataclass generator code/namespace differs")

    def build(name, args, body, locals=(), return_type=False):
        local_names = list(locals) + (["_return_type"] if return_type else [])
        text = (
            f"def __create_fn__({', '.join(local_names)}):\n"
            f" def {name}({','.join(args)})"
            + ("->_return_type" if return_type else "")
            + ":\n"
            + "\n".join(f"  {line}" for line in body)
            + f"\n return {name}"
        )
        choices = [
            code
            for code in codes(compile(text, "<string>", "exec", dont_inherit=True, optimize=0))
            if code.co_name == name
        ]
        if len(choices) != 1:
            raise ValueError("Independent generated code template ambiguous")
        return choices[0]

    init = build(
        "__init__",
        ["self"] + [f"{n}:_type_{n}=_dflt_{n}" for n in names],
        [f"self.{n}={n}" for n in names],
        [f"_type_{n}" for n in names]
        + ["MISSING", "_HAS_DEFAULT_FACTORY", "__dataclass_builtins_object__"]
        + [f"_dflt_{n}" for n in names],
        True,
    )
    repr_body = (
        'return self.__class__.__qualname__ + f"('
        + ", ".join(f"{n}={{self.{n}!r}}" for n in names)
        + ')"'
    )
    left = "(" + ",".join(f"self.{n}" for n in names) + ",)"
    right = "(" + ",".join(f"other.{n}" for n in names) + ",)"
    eq = build(
        "__eq__",
        ("self", "other"),
        [
            "if other.__class__ is self.__class__:",
            f" return {left}=={right}",
            "return NotImplemented",
        ],
    )
    return fields, {
        "__init__": init,
        "__repr__": build("__repr__", ("self",), [repr_body]),
        "__eq__": eq,
    }


def generated_defaults(cls, fields, class_source):
    """Compare only source literals and explicit source enum literal defaults."""
    namespace = vars(sys.modules[cls.__module__])
    members = vars(cls)
    annotations = members.get("__annotations__")
    names = [field.target.id for field in fields]
    if type(annotations) is not dict or list(annotations) != names:
        raise ValueError("Independent generated field order differs")
    defaults = []
    tree = ast.parse(class_source)
    for field in fields:
        node = field.value
        actual = members.get(field.target.id)
        if type(node) is ast.Constant and type(node.value) in (str, int, bool, type(None)):
            if type(actual) is not type(node.value) or actual != node.value:
                raise ValueError("Independent literal generated default differs")
        elif type(node) is ast.Attribute and type(node.value) is ast.Name:
            enum = namespace.get(node.value.id)
            declarations = [
                n for n in tree.body if type(n) is ast.ClassDef and n.name == node.value.id
            ]
            if (
                type(enum) is not EnumMeta
                or EnumMeta.__getattribute__ is not type.__getattribute__
                or len(declarations) != 1
                or type(actual) is not enum
                or vars(enum).get(node.attr) is not actual
            ):
                raise ValueError("Independent generated enum default binding differs")
            values = [
                n.value
                for n in declarations[0].body
                if type(n) is ast.Assign
                and len(n.targets) == 1
                and type(n.targets[0]) is ast.Name
                and n.targets[0].id == node.attr
            ]
            if (
                len(values) != 1
                or type(values[0]) is not ast.Constant
                or type(values[0].value) is not str
                or object.__getattribute__(actual, "__dict__").get("_value_") != values[0].value
            ):
                raise ValueError("Independent generated enum literal differs")
        else:
            raise ValueError("Unsupported independently generated default expression")
        defaults.append(actual)
    function = members["__init__"]
    if (
        function.__defaults__ is None
        or len(function.__defaults__) != len(defaults)
        or any(a is not b for a, b in zip(function.__defaults__, defaults, strict=True))
        or function.__kwdefaults__ is not None
    ):
        raise ValueError("Original generated init default bindings differ")
    return tuple(defaults)
