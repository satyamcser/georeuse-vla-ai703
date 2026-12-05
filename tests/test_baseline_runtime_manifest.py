import copy
import hashlib

import pytest

from georeuse.experiments.baseline_runtime_manifest import validate_runtime_manifest


SOURCE = """class Base:
    def forward(self):
        return None

class Child(Base):
    @staticmethod
    def selected():
        return None

def helper():
    return None
"""


def origin(path, qualname, line):
    return {"path": path, "qualname": qualname, "firstlineno": line}


def method(path, qualname, line, decorators=()):
    return {**origin(path, qualname, line), "decorators": list(decorators)}


def fixture(tmp_path):
    source = tmp_path / "declared.py"
    source.write_text(SOURCE)
    path = str(source.resolve())
    pin = {"archive": path, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    return {
        "schema": "source-declared-runtime-manifest-v1",
        "scope": "pre-initialize exact registered Python runtime sources",
        "sources": {path: pin},
        "classes": {
            "declared.Base": {
                "path": path,
                "qualname": "Base",
                "bases": [],
                "base_classes": ["builtins.object"],
                "mro": ["declared.Base", "builtins.object"],
                "methods": {"forward": method(path, "Base.forward", 2)},
            },
            "declared.Child": {
                "path": path,
                "qualname": "Child",
                "bases": ["Base"],
                "base_classes": ["declared.Base"],
                "mro": ["declared.Child", "declared.Base", "builtins.object"],
                "methods": {
                    "selected": method(path, "Child.selected", 7, ("staticmethod",))
                },
            },
        },
        "nodes": {"root:main": {"class": "declared.Child", "children": []}},
        "aliases": {},
        "globals": {"helper": {"kind": "function", "origin": origin(path, "helper", 10)}},
        "wrappers": [
            {
                "kind": "declared-test-wrapper",
                "owner": "root:main",
                "origin": origin(path, "helper", 10),
                "metadata": {"calls": 0},
            }
        ],
        "observer_callables": [origin(path, "helper", 10)],
        "generated_sources": [],
    }


def test_exact_source_class_graph_and_origins_validate(tmp_path):
    manifest = fixture(tmp_path)
    assert validate_runtime_manifest(manifest) == {
        path: record["sha256"] for path, record in manifest["sources"].items()
    }


def test_method_omission_and_source_replacement_reject(tmp_path):
    manifest = fixture(tmp_path)
    manifest["classes"]["declared.Base"]["methods"] = {}
    with pytest.raises(ValueError, match="methods"):
        validate_runtime_manifest(manifest)
    manifest = fixture(tmp_path)
    source = next(iter(manifest["sources"]))
    with open(source, "a") as stream:
        stream.write("# changed\n")
    with pytest.raises(ValueError, match="changed"):
        validate_runtime_manifest(manifest)


def test_false_mro_and_direct_base_mapping_reject(tmp_path):
    manifest = fixture(tmp_path)
    manifest["classes"]["declared.Child"]["mro"] = [
        "declared.Child",
        "builtins.object",
    ]
    with pytest.raises(ValueError, match="MRO"):
        validate_runtime_manifest(manifest)
    manifest = fixture(tmp_path)
    manifest["classes"]["declared.Child"]["base_classes"] = ["builtins.object"]
    with pytest.raises(ValueError, match="MRO"):
        validate_runtime_manifest(manifest)


def test_broad_unused_source_rejects(tmp_path):
    manifest = fixture(tmp_path)
    extra = tmp_path / "extra.py"
    extra.write_text("def unrelated():\n    return None\n")
    path = str(extra.resolve())
    manifest["sources"][path] = {
        "archive": path,
        "sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
    }
    with pytest.raises(ValueError, match="Unused broad source"):
        validate_runtime_manifest(manifest)


def test_disconnected_node_alias_and_wrapper_owner_reject(tmp_path):
    manifest = fixture(tmp_path)
    manifest["nodes"]["root:orphan.child"] = {
        "class": "declared.Base",
        "children": [],
    }
    with pytest.raises(ValueError, match="Disconnected"):
        validate_runtime_manifest(manifest)
    manifest = fixture(tmp_path)
    manifest["aliases"]["root:main.alias"] = "root:missing"
    with pytest.raises(ValueError, match="alias"):
        validate_runtime_manifest(manifest)
    manifest = fixture(tmp_path)
    manifest["wrappers"][0]["owner"] = "root:missing"
    with pytest.raises(ValueError, match="owner"):
        validate_runtime_manifest(manifest)


def test_generated_method_requires_declared_pinned_sources(tmp_path):
    manifest = fixture(tmp_path)
    generated = tmp_path / "generated.py"
    generated.write_text("VALUE = 1\n")
    path = str(generated.resolve())
    manifest["sources"][path] = {
        "archive": path,
        "sha256": hashlib.sha256(generated.read_bytes()).hexdigest(),
    }
    manifest["generated_sources"] = [path]
    manifest["classes"]["declared.Child"]["methods"]["__init__"] = {
        "generated_sources": [path]
    }
    manifest["classes"]["declared.Child"]["mro"] = [
        "declared.Child",
        "declared.Base",
        "builtins.object",
    ]
    validate_runtime_manifest(manifest)
    broken = copy.deepcopy(manifest)
    broken["classes"]["declared.Child"]["methods"]["__init__"] = {
        "generated_sources": ["/missing.py"]
    }
    with pytest.raises(ValueError, match="generated"):
        validate_runtime_manifest(broken)

