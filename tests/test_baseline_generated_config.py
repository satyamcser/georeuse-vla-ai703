import ast
import dataclasses
import functools
import hashlib
import inspect
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

from georeuse.experiments import baseline_generated_config as generator
from georeuse.experiments import baseline_python_reference as reference
from georeuse.experiments.baseline_runtime_capture import _inspect_callables
from georeuse.experiments.baseline_runtime_graph import capture_runtime_graph


@dataclass
class Config:
    active: bool = False
    count: int = 7
    label: str = "original"


def endpoint():
    raise AssertionError("The original endpoint must never be invoked")


def book():
    path = Path(__file__).resolve()
    tree = ast.parse(path.read_bytes())
    node = next(n for n in tree.body if type(n) is ast.FunctionDef and n.name == "endpoint")
    files = (
        path,
        Path(ast.__file__).resolve(),
        Path(dataclasses.__file__).resolve(),
        Path(functools.__file__).resolve(),
        Path(inspect.__file__).resolve(),
        Path(generator.__file__).resolve(),
    )
    return {
        "schema": "source-declared-preinitialize-python-v1",
        "classes": {
            "cfg": {
                "module": __name__,
                "name": "Config",
                "mro": [__name__ + ".Config", "builtins.object"],
                "methods": {
                    __name__ + ".Config": {
                        n: {"generated": n} for n in ("__init__", "__repr__", "__eq__")
                    }
                },
            }
        },
        "endpoints": {
            "original": {
                "module": __name__,
                "name": "endpoint",
                "origin": {"path": str(path), "firstlineno": node.lineno, "name": "endpoint"},
            }
        },
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "generated_dataclasses": {
            "cfg": {
                "class_source": str(path),
                "generator_source": str(Path(dataclasses.__file__).resolve()),
            }
        },
    }


class GeneratedConfigTests(unittest.TestCase):
    def test_other_pristine_generator_in_same_pinned_file_is_not_original(self):
        with patch.object(dataclasses, "_repr_fn", dataclasses._cmp_fn):
            with self.assertRaisesRegex(ValueError, "generator code/namespace"):
                reference.PythonReferenceWitness(book())

    def test_generated_binding_book_replacement_is_not_accepted(self):
        witness = reference.PythonReferenceWitness(book())
        witness.generated_bindings = ()
        with self.assertRaisesRegex(ValueError, "binding book identity"):
            witness.validate()
        witness.close()

    def test_independent_generated_code_with_original_graph_connection(self):
        witness = reference.PythonReferenceWitness(book())
        self.assertEqual(len(witness.generated_bindings), 3)
        cfg = Config()
        witness.validate({"cfg": cfg})
        libraries = {name: vars(Config)[name] for name in ("__init__", "__repr__", "__eq__")}
        graph = capture_runtime_graph(
            {"cfg": cfg},
            enabled=True,
            libraries=libraries,
            generated_bindings=witness.generated_bindings,
        )
        self.assertIn(str(Path(dataclasses.__file__).resolve()), graph.validate()["source_pins"])
        self.assertFalse(witness.summary()["policy_consumption_verified"])
        graph.close()
        witness.close()

    def test_source_only_refusal_and_unknown_generated_record(self):
        with self.assertRaisesRegex(ValueError, "independently validated"):
            _inspect_callables((Config.__init__,))
        with self.assertRaisesRegex(ValueError, "immutable generated"):
            _inspect_callables((Config.__init__,), generated_bindings=[])

    def test_generated_code_substitution_before_capture_rejected(self):
        code = Config.__init__.__code__.replace(co_consts=(None, "altered"))
        original = Config.__init__
        function = FunctionType(code, globals(), argdefs=original.__defaults__)
        with patch.object(Config, "__init__", function):
            with self.assertRaisesRegex(ValueError, "generated config code/namespace"):
                reference.PythonReferenceWitness(book())

    def test_generator_code_substitution_rejected_before_observation(self):
        function = FunctionType(
            dataclasses._create_fn.__code__.replace(co_consts=(None,)), vars(dataclasses)
        )
        with patch.object(dataclasses, "_create_fn", function):
            with self.assertRaisesRegex(ValueError, "generator code/namespace"):
                reference.PythonReferenceWitness(book())

    def test_class_default_mutation_before_and_after_capture_rejected(self):
        with patch.object(Config, "count", 8):
            with self.assertRaisesRegex(ValueError, "literal generated default"):
                reference.PythonReferenceWitness(book())
        witness = reference.PythonReferenceWitness(book())
        with patch.object(Config, "count", 8):
            with self.assertRaisesRegex(ValueError, "literal generated default"):
                witness.validate()
        witness.close()

    def test_generated_code_mutation_invalidates_graph_and_python_witness(self):
        witness = reference.PythonReferenceWitness(book())
        cfg = Config()
        graph = capture_runtime_graph(
            {"cfg": cfg},
            enabled=True,
            libraries={"init": Config.__init__},
            generated_bindings=witness.generated_bindings,
        )
        original = Config.__init__.__code__
        try:
            Config.__init__.__code__ = original.replace(co_consts=(None, "changed"))
            with self.assertRaisesRegex(ValueError, "Generated callable code"):
                graph.validate()
            with self.assertRaisesRegex(ValueError, "Generated callable code"):
                witness.validate()
        finally:
            Config.__init__.__code__ = original
            graph.close()
            witness.close()

    def test_generated_declaration_cannot_omit_methods_or_change_source(self):
        for mode in ("methods", "source", "generator", "class"):
            declaration = book()
            if mode == "methods":
                del declaration["classes"]["cfg"]["methods"][__name__ + ".Config"]["__eq__"]
            elif mode == "source":
                declaration["sources"][str(Path(__file__).resolve())] = "a" * 64
            elif mode == "generator":
                declaration["generated_dataclasses"]["cfg"]["generator_source"] = str(
                    Path(__file__).resolve()
                )
            else:
                declaration["generated_dataclasses"]["other"] = declaration[
                    "generated_dataclasses"
                ]["cfg"]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                reference.PythonReferenceWitness(declaration)

    def test_original_cli_cannot_override_generated_bindings_from_json(self):
        path = Path("baselines/vla_cache/run_libero_full_policy_baseline.py")
        tree = ast.parse(path.read_bytes())
        self.assertTrue(
            any(
                type(n) is ast.keyword
                and n.arg == "generated_bindings"
                and type(n.value) is ast.Attribute
                and n.value.attr == "generated_bindings"
                for n in ast.walk(tree)
            )
        )
