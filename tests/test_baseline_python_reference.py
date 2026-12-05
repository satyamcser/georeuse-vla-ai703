import ast
import contextlib
import functools
import hashlib
import random
import sys
import unittest
from pathlib import Path
from types import FunctionType, ModuleType
from unittest.mock import patch

from georeuse.experiments import baseline_python_reference as reference

VALUE = 7


class DeclaredNode:
    def forward(self, x):
        return x + VALUE


class OtherNode:
    def forward(self, x):
        return x - VALUE


def endpoint(x):
    return x + VALUE


class GenerationMixin:
    pass


def add_generation_mixin_to_remote_model(model_class):
    return type(model_class.__name__, (model_class, GenerationMixin), dict(vars(model_class)))


def fixture():
    file = Path(__file__).resolve()
    tree = ast.parse(file.read_bytes())
    node = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeclaredNode"
    )
    methods = {
        node.name: {"path": str(file), "firstlineno": node.lineno, "name": node.name}
        for node in node.body
        if isinstance(node, ast.FunctionDef)
    }
    original = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "endpoint"
    )
    return {
        "schema": "source-declared-preinitialize-python-v1",
        "classes": {
            "model": {
                "module": __name__,
                "name": "DeclaredNode",
                "mro": [__name__ + ".DeclaredNode", "builtins.object"],
                "methods": {__name__ + ".DeclaredNode": methods},
            },
        },
        "endpoints": {
            "original": {
                "module": __name__,
                "name": "endpoint",
                "origin": {
                    "path": str(file),
                    "firstlineno": original.lineno,
                    "name": original.name,
                },
            }
        },
        "sources": {str(file): hashlib.sha256(file.read_bytes()).hexdigest()},
    }


@contextlib.contextmanager
def attribute(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


@contextlib.contextmanager
def generated_model_fixture():
    generation = ModuleType("transformers.generation.utils")
    generation.GenerationMixin = GenerationMixin
    auto = ModuleType("transformers.models.auto.auto_factory")
    auto.add_generation_mixin_to_remote_model = add_generation_mixin_to_remote_model
    book = fixture()
    book["generated_model_with_generation_mixin"] = True
    mixin_name = __name__ + ".GenerationMixin"
    book["classes"]["generation_mixin"] = {
        "module": generation.__name__,
        "name": "GenerationMixin",
        "mro": [mixin_name, "builtins.object"],
        "methods": {mixin_name: {}},
    }
    tree = ast.parse(Path(__file__).read_bytes())
    factory = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "add_generation_mixin_to_remote_model"
    )
    book["endpoints"]["generation_mixin_factory"] = {
        "module": auto.__name__,
        "name": factory.name,
        "origin": {
            "path": str(Path(__file__).resolve()), "name": factory.name,
            "firstlineno": factory.lineno,
        },
    }
    with patch.dict(sys.modules, {generation.__name__: generation, auto.__name__: auto}):
        yield book, auto


class ReferenceTests(unittest.TestCase):
    def test_default_off_no_source_inspection(self):
        with patch.object(reference, "PythonReferenceWitness", side_effect=AssertionError):
            self.assertIsNone(reference.capture_python_reference(enabled=False))
            self.assertIsNone(reference.capture_python_reference(enabled=None))
            with self.assertRaisesRegex(ValueError, "explicit boolean"):
                reference.capture_python_reference(enabled=1)

    def test_actual_entry_default_off_and_explicit_inputs(self):
        from analysis import stage1_full_policy_python_connection as entry

        with patch.object(entry, "connection", side_effect=AssertionError):
            self.assertEqual(entry.main([]), 0)
            with self.assertRaisesRegex(ValueError, "Explicit independent"):
                entry.main(["--execute"])

    def test_source_code_and_raw_role_read_no_model_call_rng_effect(self):
        witness = reference.PythonReferenceWitness(fixture())
        rng = random.getstate()
        node = DeclaredNode()
        node._modules = {}
        witness.validate({"model": node})
        self.assertEqual(rng, random.getstate())
        witness.close()
        self.assertTrue(witness.summary()["closed"])
        self.assertEqual(witness.summary()["declared_classes"], 1)
        with self.assertRaisesRegex(ValueError, "closed/invalid"):
            witness.validate()

    def test_method_replaced_before_first_observation_rejected(self):
        witness = reference.PythonReferenceWitness(fixture())
        with patch.object(DeclaredNode, "forward", OtherNode.forward):
            with self.assertRaisesRegex(ValueError, "method binding"):
                witness.validate()
        self.assertFalse(witness.valid)
        witness.close()

    def test_same_source_method_replaced_before_capture_rejected(self):
        bad = endpoint.__code__.replace(co_consts=(None, "not-source-code"))
        function = FunctionType(bad, globals(), "endpoint")
        with patch.object(sys.modules[__name__], "endpoint", function):
            with self.assertRaisesRegex(ValueError, "differs from independently pinned source"):
                reference.PythonReferenceWitness(fixture())

    def test_other_pristine_method_in_same_pinned_file_cannot_replace_declared_origin(self):
        with patch.object(DeclaredNode, "forward", OtherNode.forward):
            with self.assertRaisesRegex(ValueError, "method source origins"):
                reference.PythonReferenceWitness(fixture())

    def test_other_pristine_endpoint_cannot_replace_declared_origin(self):
        with patch.object(sys.modules[__name__], "endpoint", OtherNode.forward):
            with self.assertRaisesRegex(ValueError, "endpoint source origin"):
                reference.PythonReferenceWitness(fixture())

    def test_cloned_code_with_foreign_global_dictionary_rejected(self):
        function = FunctionType(endpoint.__code__, dict(globals()), "endpoint")
        with patch.object(sys.modules[__name__], "endpoint", function):
            with self.assertRaisesRegex(ValueError, "global namespace"):
                reference.PythonReferenceWitness(fixture())

    def test_unknown_registered_child_fails_before_any_forward(self):
        witness = reference.PythonReferenceWitness(fixture())
        node = DeclaredNode()
        node._modules = {"unknown": OtherNode()}
        with self.assertRaisesRegex(ValueError, "Registered Python class absent"):
            witness.validate({"model": node})
        witness.close()

    def test_generated_model_class_requires_the_independent_declaration(self):
        value = add_generation_mixin_to_remote_model(DeclaredNode)()
        value._modules = {}
        with self.assertRaisesRegex(ValueError, "Actual role class differs"):
            reference.PythonReferenceWitness(fixture()).validate({"model": value})
        with generated_model_fixture() as (book, _):
            witness = reference.PythonReferenceWitness(book)
            rng = random.getstate()
            snapshot = dict(value.__dict__)
            witness.validate({"model": value})
            witness.validate({"model": value})
            self.assertTrue(witness.summary()["generated_model_class_verified"])
            self.assertEqual(value.__dict__, snapshot)
            self.assertEqual(random.getstate(), rng)
            witness.close()
            self.assertFalse(witness.summary()["generated_model_class_verified"])

    def test_generated_model_class_rejects_plain_namespace_and_identity_changes(self):
        with generated_model_fixture() as (book, _):
            for mode, message in (
                ("plain export", "Generated model class differs"),
                ("changed namespace", "namespace differs"),
                ("recreated class", "Generated model class differs"),
            ):
                with self.subTest(mode=mode):
                    witness = reference.PythonReferenceWitness(book)
                    model_class = add_generation_mixin_to_remote_model(DeclaredNode)
                    value = model_class()
                    witness.validate({"model": value})
                    if mode == "plain export":
                        value = DeclaredNode()
                    elif mode == "changed namespace":
                        model_class.extra = 1
                    else:
                        value = add_generation_mixin_to_remote_model(DeclaredNode)()
                    with self.assertRaisesRegex(ValueError, message):
                        witness.validate({"model": value})
                    self.assertFalse(witness.valid)

    def test_generated_model_rejects_missing_or_replaced_factory(self):
        with generated_model_fixture() as (book, auto):
            witness = reference.PythonReferenceWitness(book)
            with attribute(auto, "add_generation_mixin_to_remote_model", endpoint):
                with self.assertRaisesRegex(ValueError, "export/global binding changed"):
                    witness.validate({"model": add_generation_mixin_to_remote_model(DeclaredNode)()})
            del book["endpoints"]["generation_mixin_factory"]
            with self.assertRaisesRegex(ValueError, "independently declared base, mixin and factory"):
                reference.PythonReferenceWitness(book)

    def test_generated_model_rejects_unknown_children_and_instance_methods(self):
        with generated_model_fixture() as (book, _):
            value = add_generation_mixin_to_remote_model(DeclaredNode)()
            value._modules = {"unknown": OtherNode()}
            with self.assertRaisesRegex(ValueError, "Registered Python class absent"):
                reference.PythonReferenceWitness(book).validate({"model": value})
            value._modules.clear()
            value.forward = endpoint
            with self.assertRaisesRegex(ValueError, "Instance-installed Python methods"):
                reference.PythonReferenceWitness(book).validate({"model": value})

    def test_instance_method_override_not_learned_from_candidate(self):
        witness = reference.PythonReferenceWitness(fixture())
        node = DeclaredNode()
        node._modules = {}
        node.forward = endpoint
        with self.assertRaisesRegex(ValueError, "independent factory reference"):
            witness.validate({"model": node})
        witness.close()

    def test_export_global_code_defaults_mutations_latch_invalid(self):
        for mode in ("export", "global", "code", "defaults", "extra-method", "book"):
            with self.subTest(mode=mode):
                witness = reference.PythonReferenceWitness(fixture())
                if mode == "export":
                    change = patch.object(sys.modules[__name__], "DeclaredNode", OtherNode)
                elif mode == "global":
                    change = patch.dict(globals(), VALUE=8)
                elif mode == "code":
                    change = attribute(endpoint, "__code__", OtherNode.forward.__code__)
                elif mode == "defaults":
                    change = attribute(endpoint, "__defaults__", (4,))
                elif mode == "extra-method":
                    change = patch.object(DeclaredNode, "extra", endpoint, create=True)
                else:
                    change = patch.dict(witness.classes, model=OtherNode)
                with change, self.assertRaises(ValueError):
                    witness.validate()
                self.assertFalse(witness.valid)
                witness.close()

    def test_explicit_owned_wrapper_only_not_spoofed_wrapped_attribute(self):
        witness = reference.PythonReferenceWitness(fixture())
        original = endpoint

        @functools.wraps(original)
        def owned(x):
            return original(x)

        with patch.object(sys.modules[__name__], "endpoint", owned):
            witness.validate(owned_wrappers=(owned,))
            with self.assertRaisesRegex(ValueError, "export/global"):
                witness.validate()
        witness.close()

    def test_reference_mro_pin_and_required_shapes_fail_closed(self):
        for mode in ("mro", "pin", "missing-endpoints", "unknown-schema"):
            book = fixture()
            if mode == "mro":
                book["classes"]["model"]["mro"] = ["builtins.object"]
            elif mode == "pin":
                book["sources"] = {str(Path(__file__).resolve()): "a" * 64}
            elif mode == "missing-endpoints":
                book["endpoints"] = {}
            else:
                book["schema"] = "unknown"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                reference.PythonReferenceWitness(book)

    def test_custom_metaclass_lookup_not_executed_by_observer(self):
        calls = []

        class Meta(type):
            def __getattribute__(cls, name):
                calls.append(name)
                return type.__getattribute__(cls, name)

        class CustomNode(metaclass=Meta):
            pass

        book = fixture()
        book["classes"]["model"]["name"] = "CustomNode"
        with patch.dict(globals(), CustomNode=CustomNode):
            with self.assertRaisesRegex(ValueError, "Unsupported Python metaclass"):
                reference.PythonReferenceWitness(book)
        self.assertEqual(calls, [])
