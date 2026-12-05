"""Offline source-declared runtime manifest validation; never imports a policy."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

MAX_SOURCE_BYTES = 8 * 1024 * 1024
SHA256 = re.compile(r"[0-9a-f]{64}")
SCHEMA = "source-declared-runtime-manifest-v1"


def _source(record):
    if (
        type(record) is not dict
        or set(record) != {"archive", "sha256"}
        or type(record["archive"]) is not str
        or type(record["sha256"]) is not str
        or SHA256.fullmatch(record["sha256"]) is None
    ):
        raise ValueError("Exact archived source pin required")
    path = Path(record["archive"])
    before = path.stat()
    with path.open("rb") as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)
    after = path.stat()
    stable = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if (
        len(data) > MAX_SOURCE_BYTES
        or any(getattr(before, name) != getattr(after, name) for name in stable)
        or hashlib.sha256(data).hexdigest() != record["sha256"]
    ):
        raise ValueError("Archived source changed or exceeded bound")
    return data


def _name(node):
    return ast.unparse(node)


def _decorators(node):
    return [_name(value) for value in node.decorator_list]


def _indexes(data):
    tree = ast.parse(data)
    classes, callables = {}, {}

    def visit(body, prefix=()):
        for node in body:
            if isinstance(node, ast.ClassDef):
                qualname = ".".join((*prefix, node.name))
                methods = {}
                for member in node.body:
                    if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    decorators = _decorators(member)
                    if any(name in ("property", "cached_property") for name in decorators):
                        continue
                    methods[member.name] = {
                        "firstlineno": member.lineno,
                        "decorators": decorators,
                    }
                classes[qualname] = {
                    "firstlineno": node.lineno,
                    "bases": [_name(value) for value in node.bases],
                    "methods": methods,
                }
                visit(node.body, (*prefix, node.name))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join((*prefix, node.name))
                callables[qualname] = {
                    "firstlineno": node.lineno,
                    "decorators": _decorators(node),
                }
                visit(node.body, (*prefix, node.name, "<locals>"))

    visit(tree.body)
    return classes, callables


def _origin(spec, sources, indexes, used, *, generated=False):
    if generated:
        if (
            type(spec) is not dict
            or set(spec) != {"generated_sources"}
            or type(spec["generated_sources"]) is not list
            or not spec["generated_sources"]
            or any(path not in sources for path in spec["generated_sources"])
        ):
            raise ValueError("Exact generated callable sources required")
        used.update(spec["generated_sources"])
        return
    if (
        type(spec) is not dict
        or set(spec) != {"path", "qualname", "firstlineno"}
        or spec["path"] not in sources
        or type(spec["qualname"]) is not str
        or type(spec["firstlineno"]) is not int
    ):
        raise ValueError("Exact source callable origin required")
    actual = indexes[spec["path"]][1].get(spec["qualname"])
    if actual is None or actual["firstlineno"] != spec["firstlineno"]:
        raise ValueError("Declared callable source origin differs")
    used.add(spec["path"])


def _c3(label, classes, pending, memo):
    if label == "builtins.object":
        return [label]
    if label in memo:
        return memo[label]
    if label in pending:
        raise ValueError("Cyclic declared class inheritance")
    pending.add(label)
    bases = classes[label]["base_classes"]
    sequences = [_c3(base, classes, pending, memo)[:] for base in bases]
    sequences.append(bases[:])
    result = [label]
    while any(sequences):
        sequences = [sequence for sequence in sequences if sequence]
        candidate = next(
            (
                sequence[0]
                for sequence in sequences
                if all(sequence[0] not in other[1:] for other in sequences)
            ),
            None,
        )
        if candidate is None:
            raise ValueError("Inconsistent declared class inheritance")
        result.append(candidate)
        sequences = [
            sequence[1:] if sequence and sequence[0] == candidate else sequence
            for sequence in sequences
        ]
    pending.remove(label)
    memo[label] = result
    return result


def _classes(manifest, sources, indexes, used):
    classes = manifest["classes"]
    if type(classes) is not dict or not classes or len(classes) > 512:
        raise ValueError("Bounded concrete class declarations required")
    for label, spec in classes.items():
        if (
            type(label) is not str
            or not label
            or type(spec) is not dict
            or set(spec)
            != {"path", "qualname", "bases", "base_classes", "mro", "methods"}
            or spec["path"] not in sources
            or type(spec["qualname"]) is not str
            or type(spec["bases"]) is not list
            or type(spec["base_classes"]) is not list
            or len(spec["base_classes"]) != max(1, len(spec["bases"]))
            or type(spec["mro"]) is not list
            or not spec["mro"]
            or spec["mro"][0] != label
            or any(
                type(value) is not str or not value
                for value in (*spec["bases"], *spec["base_classes"], *spec["mro"])
            )
            or type(spec["methods"]) is not dict
        ):
            raise ValueError("Exact concrete class declaration required")
        actual = indexes[spec["path"]][0].get(spec["qualname"])
        if actual is None or actual["bases"] != spec["bases"]:
            raise ValueError("Declared class source/bases differ")
        expected_methods = {}
        for name, origin in spec["methods"].items():
            if type(name) is not str or not name:
                raise ValueError("Named class method declaration required")
            generated = type(origin) is dict and "generated_sources" in origin
            if generated:
                _origin(origin, sources, indexes, used, generated=True)
            else:
                if (
                    type(origin) is not dict
                    or set(origin) != {"path", "qualname", "firstlineno", "decorators"}
                    or type(origin["decorators"]) is not list
                ):
                    raise ValueError("Exact class method origin required")
                compact = {key: origin[key] for key in ("path", "qualname", "firstlineno")}
                _origin(compact, sources, indexes, used)
                expected_methods[name] = {
                    "firstlineno": origin["firstlineno"],
                    "decorators": origin["decorators"],
                }
        if set(actual["methods"]) != set(expected_methods):
            generated_names = {
                name
                for name, origin in spec["methods"].items()
                if type(origin) is dict and "generated_sources" in origin
            }
            if set(actual["methods"]) != set(expected_methods) - generated_names:
                raise ValueError("All direct source class methods must be declared exactly")
        if any(actual["methods"].get(name) != value for name, value in expected_methods.items()):
            raise ValueError("Declared class method source differs")
        used.add(spec["path"])
    for label, spec in classes.items():
        if len(spec["bases"]) == 0 and spec["base_classes"] != ["builtins.object"]:
            raise ValueError("Implicit object base declaration required")
        if any(
            value != "builtins.object" and value not in classes
            for value in (*spec["base_classes"], *spec["mro"])
        ):
            raise ValueError("Every non-object MRO class requires a declaration")
    memo = {}
    for label, spec in classes.items():
        if _c3(label, classes, set(), memo) != spec["mro"]:
            raise ValueError("Declared MRO differs from source-declared direct bases")


def _graph(manifest):
    classes, nodes, aliases = manifest["classes"], manifest["nodes"], manifest["aliases"]
    if (
        type(nodes) is not dict
        or not nodes
        or len(nodes) > 10000
        or type(aliases) is not dict
        or len(nodes) + len(aliases) > 10000
    ):
        raise ValueError("Bounded exact registered graph required")
    for path, node in nodes.items():
        if (
            type(path) is not str
            or not path.startswith("root:")
            or type(node) is not dict
            or set(node) != {"class", "children"}
            or node["class"] not in classes
            or type(node["children"]) is not list
            or len(set(node["children"])) != len(node["children"])
            or any(
                type(name) is not str or not name or "." in name for name in node["children"]
            )
        ):
            raise ValueError("Exact registered node declaration required")
        for name in node["children"]:
            child = f"{path}.{name}"
            if (child in nodes) == (child in aliases):
                raise ValueError("Every registered child must have one node or alias declaration")
    for path, target in aliases.items():
        if (
            type(path) is not str
            or type(target) is not str
            or path in nodes
            or target not in nodes
        ):
            raise ValueError("Exact earlier-node alias required")
    roots = [
        path
        for path in (*nodes, *aliases)
        if path.startswith("root:") and "." not in path
    ]
    if not roots:
        raise ValueError("At least one registered root required")
    reachable = set()

    def visit(path):
        if path in aliases:
            reachable.add(path)
            return
        if path in reachable:
            return
        reachable.add(path)
        for name in nodes[path]["children"]:
            visit(f"{path}.{name}")

    for root in roots:
        visit(root)
    if reachable != nodes.keys() | aliases.keys():
        raise ValueError("Disconnected registered graph declaration")


def validate_runtime_manifest(manifest):
    """Validate one exact pre-initialize source/graph declaration and return pins."""
    required = {
        "schema",
        "scope",
        "sources",
        "classes",
        "nodes",
        "aliases",
        "globals",
        "wrappers",
        "observer_callables",
        "generated_sources",
    }
    if type(manifest) is not dict or set(manifest) != required or manifest["schema"] != SCHEMA:
        raise ValueError("Exact runtime manifest schema required")
    if manifest["scope"] != "pre-initialize exact registered Python runtime sources":
        raise ValueError("Exact pre-initialize manifest scope required")
    sources = manifest["sources"]
    if type(sources) is not dict or not sources or len(sources) > 512:
        raise ValueError("Bounded exact source dictionary required")
    indexes = {}
    for path, record in sources.items():
        if type(path) is not str or not Path(path).is_absolute():
            raise ValueError("Canonical runtime source path required")
        indexes[path] = _indexes(_source(record))
    used = set()
    _classes(manifest, sources, indexes, used)
    _graph(manifest)
    for label, spec in manifest["globals"].items():
        if type(label) is not str or type(spec) is not dict or spec.get("kind") not in (
            "class",
            "function",
        ):
            raise ValueError("Exact selected global declaration required")
        if spec["kind"] == "class":
            if set(spec) != {"kind", "class"} or spec["class"] not in manifest["classes"]:
                raise ValueError("Selected global class absent from manifest")
        else:
            if set(spec) != {"kind", "origin"}:
                raise ValueError("Selected global function origin required")
            _origin(spec["origin"], sources, indexes, used)
    if type(manifest["wrappers"]) is not list or len(manifest["wrappers"]) > 256:
        raise ValueError("Bounded wrapper declarations required")
    for wrapper in manifest["wrappers"]:
        if type(wrapper) is not dict or set(wrapper) != {"kind", "owner", "origin", "metadata"}:
            raise ValueError("Exact wrapper declaration required")
        if wrapper["owner"] not in manifest["nodes"] or type(wrapper["metadata"]) is not dict:
            raise ValueError("Wrapper owner/metadata absent from registered graph")
        _origin(wrapper["origin"], sources, indexes, used)
    if (
        type(manifest["observer_callables"]) is not list
        or not manifest["observer_callables"]
        or len(manifest["observer_callables"]) > 512
    ):
        raise ValueError("Complete bounded observer callable origins required")
    for origin in manifest["observer_callables"]:
        _origin(origin, sources, indexes, used)
    generated = manifest["generated_sources"]
    if (
        type(generated) is not list
        or len(set(generated)) != len(generated)
        or any(path not in sources for path in generated)
    ):
        raise ValueError("Exact generated source declarations required")
    used.update(generated)
    for node in manifest["nodes"].values():
        used.add(manifest["classes"][node["class"]]["path"])
        used.update(
            manifest["classes"][label]["path"]
            for label in manifest["classes"][node["class"]]["mro"]
            if label != "builtins.object"
        )
    if used != sources.keys():
        raise ValueError("Unused broad source or missing source contributor in manifest")
    return {path: record["sha256"] for path, record in sources.items()}

