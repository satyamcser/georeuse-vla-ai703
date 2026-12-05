import ast
import copy
import functools
import hashlib
import random
import unittest
from pathlib import Path
from types import FunctionType

from georeuse.experiments.baseline_python_reference import PythonReferenceWitness


class Vision:
    def get_intermediate_layers(self, x, n):
        raise AssertionError("Observation must not invoke the model")


def unpack_tuple(fn):
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        return result[0] if isinstance(result, tuple) else result

    return wrapper


def bound_forward(self, x):
    raise AssertionError("Observation must not invoke the model")


def book(bound=False):
    path = Path(__file__).resolve()
    tree = ast.parse(path.read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Vision")
    factory = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == ("bound_forward" if bound else "unpack_tuple")
    )

    def origin(node):
        return {"path": str(path), "firstlineno": node.lineno, "name": node.name}

    spec = (
        {"kind": "bound-endpoint", "endpoint": "factory"}
        if bound
        else {
            "kind": "partial-factory",
            "endpoint": "factory",
            "role": "featurizer",
            "indices": [22],
            "origin": origin(factory.body[0]),
        }
    )
    return {
        "schema": "source-declared-preinitialize-python-v1",
        "classes": {
            "featurizer": {
                "module": __name__,
                "name": "Vision",
                "mro": [__name__ + ".Vision", "builtins.object"],
                "methods": {
                    __name__ + ".Vision": {
                        n.name: origin(n) for n in cls.body if isinstance(n, ast.FunctionDef)
                    }
                },
            }
        },
        "endpoints": {
            "factory": {
                "module": __name__,
                "name": factory.name,
                "origin": origin(factory),
            }
        },
        "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()},
        "instance_methods": {"featurizer": {"forward": spec}},
    }


def owner(bound=False):
    node = Vision()
    node._modules = {}
    node.forward = (
        bound_forward.__get__(node, Vision)
        if bound
        else unpack_tuple(functools.partial(node.get_intermediate_layers, n={22}))
    )
    return node


class VisionFactoryTests(unittest.TestCase):
    def test_input_reference_mutation_cannot_change_predeclared_selection(self):
        reference = book()
        witness = PythonReferenceWitness(reference)
        reference["instance_methods"]["featurizer"]["forward"]["indices"] = [21]
        node = owner()
        node.forward.__closure__[0].cell_contents.keywords["n"] = {21}
        with self.assertRaisesRegex(ValueError, "partial method/owner/selection"):
            witness.validate({"featurizer": node})
        witness.close()

    def test_same_class_distinct_roles_keep_independent_layer_selections(self):
        reference = book()
        reference["classes"]["fused_featurizer"] = copy.deepcopy(reference["classes"]["featurizer"])
        spec = copy.deepcopy(reference["instance_methods"]["featurizer"])
        spec["forward"]["role"] = "fused_featurizer"
        spec["forward"]["indices"] = [25]
        reference["instance_methods"]["fused_featurizer"] = spec
        witness, first, second = PythonReferenceWitness(reference), owner(), owner()
        second.forward.__closure__[0].cell_contents.keywords["n"] = {25}
        witness.validate({"featurizer": first, "fused_featurizer": second})
        self.assertEqual(witness.summary()["observed_instance_methods"], 2)
        second.forward.__closure__[0].cell_contents.keywords["n"] = {22}
        with self.assertRaisesRegex(ValueError, "partial method/owner/selection"):
            witness.validate({"featurizer": first, "fused_featurizer": second})
        witness.close()

    def test_original_factory_read_preserves_objects_rng_no_forward(self):
        witness = PythonReferenceWitness(book())
        node = owner()
        rng, function = random.getstate(), node.forward
        witness.validate({"featurizer": node})
        witness.validate({"featurizer": node})
        self.assertEqual(random.getstate(), rng)
        self.assertIs(node.forward, function)
        self.assertEqual(witness.summary()["observed_instance_methods"], 1)
        self.assertFalse(witness.summary()["policy_consumption_verified"])
        witness.close()

    def test_bound_endpoint_read_no_forward(self):
        witness = PythonReferenceWitness(book(True))
        witness.validate({"featurizer": owner(True)})
        witness.close()

    def test_factory_code_namespace_defaults_attributes_fail_closed(self):
        for mode in ("code", "filename", "globals", "defaults", "kwdefaults", "attribute"):
            with self.subTest(mode=mode):
                witness, node = PythonReferenceWitness(book()), owner()
                function = node.forward
                if mode == "code":
                    function.__code__ = function.__code__.replace(co_consts=(None, 9))
                elif mode == "filename":
                    function.__code__ = function.__code__.replace(co_filename="<forged>")
                elif mode == "globals":
                    node.forward = FunctionType(
                        function.__code__, dict(globals()), closure=function.__closure__
                    )
                elif mode == "defaults":
                    function.__defaults__ = (1,)
                elif mode == "kwdefaults":
                    function.__kwdefaults__ = {"x": 1}
                else:
                    function.__wrapped__ = unpack_tuple
                with self.assertRaisesRegex(ValueError, "factory code/namespace/closure"):
                    witness.validate({"featurizer": node})
                self.assertFalse(witness.valid)
                witness.close()

    def test_partial_owner_selection_arguments_and_attributes_fail_closed(self):
        for mode in ("owner", "index", "boolean", "tuple", "args", "attribute", "method"):
            with self.subTest(mode=mode):
                witness, node = PythonReferenceWitness(book()), owner()
                partial = node.forward.__closure__[0].cell_contents
                if mode == "owner":
                    partial = functools.partial(owner().get_intermediate_layers, n={22})
                elif mode == "index":
                    partial.keywords["n"] = {21}
                elif mode == "boolean":
                    partial.keywords["n"] = {True}
                elif mode == "tuple":
                    partial.keywords["n"] = (22,)
                elif mode == "args":
                    partial = functools.partial(node.get_intermediate_layers, 1, n={22})
                elif mode == "method":
                    partial = functools.partial(bound_forward.__get__(node, Vision), n={22})
                else:
                    partial.tag = True
                node.forward.__closure__[0].cell_contents = partial
                with self.assertRaisesRegex(ValueError, "partial method/owner/selection"):
                    witness.validate({"featurizer": node})
                witness.close()

    def test_post_observation_same_code_replacement_rejected(self):
        witness, node = PythonReferenceWitness(book()), owner()
        witness.validate({"featurizer": node})
        node.forward = unpack_tuple(functools.partial(node.get_intermediate_layers, n={22}))
        with self.assertRaisesRegex(ValueError, "binding changed"):
            witness.validate({"featurizer": node})
        witness.close()

    def test_bound_wrong_function_and_owner_rejected(self):
        for change in (
            lambda node: bound_forward.__get__(owner(), Vision),
            lambda node: Vision.get_intermediate_layers.__get__(node, Vision),
        ):
            witness, node = PythonReferenceWitness(book(True)), owner(True)
            node.forward = change(node)
            with self.assertRaisesRegex(ValueError, "bound instance endpoint/owner"):
                witness.validate({"featurizer": node})
            witness.close()

    def test_required_override_missing_and_undeclared_override_rejected(self):
        for mode in ("missing", "extra", "child"):
            witness, node = PythonReferenceWitness(book()), owner()
            if mode == "missing":
                del node.forward
            elif mode == "extra":
                node.predict_action = bound_forward
            else:
                node._modules["foreign"] = owner()
            with self.assertRaisesRegex(ValueError, "independent factory reference"):
                witness.validate({"featurizer": node})
            witness.close()

    def test_independent_declarations_not_learned_from_candidate(self):
        for mode in ("origin", "endpoint", "indices", "role", "method", "shape"):
            reference = copy.deepcopy(book())
            spec = reference["instance_methods"]["featurizer"]["forward"]
            if mode == "origin":
                spec["origin"]["firstlineno"] += 1
            elif mode == "endpoint":
                spec["endpoint"] = "unknown"
            elif mode == "indices":
                spec["indices"] = [True]
            elif mode == "role":
                spec["role"] = "unknown"
            elif mode == "method":
                reference["instance_methods"]["featurizer"]["predict_action"] = spec
            else:
                spec["extra"] = True
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                PythonReferenceWitness(reference)
