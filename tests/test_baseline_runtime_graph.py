import functools
import gc
import random
import unittest
import weakref
from collections import OrderedDict
from types import SimpleNamespace
from unittest import mock

from georeuse.experiments import baseline_runtime_capture as runtime
from georeuse.experiments import baseline_runtime_graph as graph


class Node:
    def __init__(self, children=None):
        self._modules = {} if children is None else children
        self.calls = 0

    def forward(self, value):
        raise AssertionError("Observation executed forward")

    def predict_action(self, value):
        raise AssertionError("Observation executed predict_action")


class Processor:
    def __init__(self):
        self.image_processor = Node()
        self.config = SimpleNamespace(name_or_path="FAKE", size=[224, 224])

    def __call__(self, value):
        raise AssertionError("Observation executed processor")


def library(value):
    raise AssertionError("Observation executed library")


def wrapper(fn):
    def forward(*args, **kwargs):
        return fn(*args, **kwargs)

    return forward


def other_wrapper(fn):
    def forward(*args, **kwargs):
        return fn()

    return forward


def observe(roots, **kwargs):
    return graph.capture_runtime_graph(roots, enabled=True, **kwargs)


class RuntimeGraphTests(unittest.TestCase):
    def test_default_no_op_and_strict_boolean(self):
        class Poison:
            def __getattribute__(self, name):
                raise AssertionError("Disabled graph inspected arguments")

        for enabled in (False, None):
            self.assertIsNone(graph.capture_runtime_graph(Poison(), enabled=enabled))
        for enabled in (0, 1, "yes", []):
            with self.assertRaises(ValueError):
                graph.capture_runtime_graph(enabled=enabled)

    def test_nested_ordered_modules_aliases_optional_and_private_copies(self):
        child = Node()
        roots = {"model": Node(OrderedDict(first=child, second=child)), "noisy": None}
        witness = observe(roots)
        try:
            result = witness.validate()
            self.assertEqual(result["aliases"], {"root:model.second": "root:model.first"})
            self.assertIsNone(result["nodes"]["root:noisy"])
            self.assertEqual(result["nodes"]["root:model"]["children"], ["first", "second"])
            self.assertFalse(result["full_backend_verified"])
            result["source_pins"].clear()
            self.assertTrue(witness.validate()["source_pins"])
        finally:
            witness.close()

    def test_no_method_execution_rng_or_attribute_changes(self):
        root = Node({"child": Node()})
        before = dict(vars(root))
        rng = random.getstate()
        witness = observe({"model": root}, libraries={"loaded_library": library})
        try:
            witness.validate()
            self.assertEqual(dict(vars(root)), before)
            self.assertEqual(root.calls, 0)
            self.assertEqual(random.getstate(), rng)
        finally:
            witness.close()

    def test_all_sources_hashed_once_per_snapshot(self):
        root = Node({str(i): Node() for i in range(100)})
        original = runtime.file_pin
        with mock.patch.object(runtime, "file_pin", wraps=original) as pin:
            witness = observe({"model": root})
            count = len(witness.summary()["source_pins"])
            self.assertEqual(pin.call_count, count)
            witness.validate()
            self.assertEqual(pin.call_count, 2 * count)
        witness.close()

    def test_same_file_child_replacement_or_new_optional_child_rejects(self):
        for change in ("replace", "optional", "mapping", "root"):
            with self.subTest(change=change):
                root = Node({"child": Node(), "optional": None})
                roots = {"model": root}
                witness = observe(roots)
                if change == "replace":
                    root._modules["child"] = Node()
                elif change == "optional":
                    root._modules["optional"] = Node()
                elif change == "mapping":
                    root._modules = dict(root._modules)
                else:
                    roots["model"] = Node(root._modules)
                with self.assertRaises(ValueError):
                    witness.validate()
                witness.close()

    def test_instance_method_and_code_pointer_changes_reject(self):
        root = Node()
        root.forward = wrapper(functools.partial(library, "FAKE bound metadata"))
        witness = observe({"model": root})
        original_code = root.forward.__code__
        try:
            root.forward.__code__ = other_wrapper(library).__code__
            with self.assertRaises(ValueError):
                witness.validate()
        finally:
            root.forward.__code__ = original_code
            witness.close()
        witness = observe({"model": root})
        root.forward = library
        with self.assertRaises(ValueError):
            witness.validate()
        witness.close()

    def test_processor_attachments_and_raw_config_bindings(self):
        processor = Processor()
        witness = observe(
            {"processor": processor},
            attachments={"image_processor": (processor, ("image_processor",))},
            configurations={
                "processor": (processor, (("config", "name_or_path"), ("config", "size")))
            },
        )
        self.assertIn("attachment:image_processor", witness.validate()["nodes"])
        processor.config.size[0] = 256
        with self.assertRaises(ValueError):
            witness.validate()
        witness.close()

    def test_equal_config_owner_replacement_and_attachment_replacement_reject(self):
        for mode in ("config", "attachment"):
            with self.subTest(mode=mode):
                processor = Processor()
                witness = observe(
                    {"processor": processor},
                    attachments={"image_processor": (processor, ("image_processor",))},
                    configurations={"processor": (processor, (("config", "name_or_path"),))},
                )
                if mode == "config":
                    processor.config = SimpleNamespace(name_or_path="FAKE", size=[224, 224])
                else:
                    processor.image_processor = Node()
                with self.assertRaises(ValueError):
                    witness.validate()
                witness.close()

    def test_config_property_and_method_descriptor_not_invoked(self):
        class PropertyNode(Node):
            @property
            def config(self):
                raise AssertionError("Property executed")

        class MethodProperty(Node):
            @property
            def forward(self):
                raise AssertionError("Property executed")

        with self.assertRaises(ValueError):
            observe(
                {"model": PropertyNode()}, configurations={"cfg": (PropertyNode(), (("config",),))}
            )
        with self.assertRaises(ValueError):
            observe({"model": MethodProperty()})

    def test_registered_module_cycle_and_budget_fail_closed(self):
        root = Node()
        root._modules["cycle"] = root
        with self.assertRaises(ValueError):
            observe({"model": root})
        with self.assertRaises(ValueError):
            observe({"model": Node({"child": Node()})}, max_nodes=1)
        for budget in (0, True, 10001):
            with self.assertRaises(ValueError):
                observe({"model": Node()}, max_nodes=budget)

    def test_unknown_modules_names_roots_and_roles_reject(self):
        for children in ([Node()], {0: Node()}, {"bad.name": Node()}):
            with self.subTest(children=type(children).__name__), self.assertRaises(ValueError):
                observe({"model": Node(children)})
        for roots in ({}, [], {0: Node()}, {"": Node()}, {"model": None}):
            with self.assertRaises(ValueError):
                observe(roots)
        with self.assertRaises(ValueError):
            observe({"model": Node()}, libraries={"missing": None})

    def test_bad_metadata_rejects_without_serializer_execution(self):
        class Poison:
            def __repr__(self):
                raise AssertionError("Serializer executed")

        loop = []
        loop.append(loop)
        for value in (
            Poison(),
            float("nan"),
            {1: "invalid key"},
            loop,
            [0] * 4097,
            1 << 10000,
            {"x" * 65537: 1},
        ):
            owner = SimpleNamespace(value=value)
            with self.assertRaises(ValueError):
                observe({"model": Node()}, configurations={"cfg": (owner, (("value",),))})

    def test_tuple_list_and_scalar_metadata_distinguished(self):
        owner = SimpleNamespace(value=(1, True, None, {"finite": 0.5}))
        witness = observe({"model": Node()}, configurations={"cfg": (owner, (("value",),))})
        self.assertEqual(
            witness.validate()["configurations"]["cfg"][0]["value"]["sequence_type"], "tuple"
        )
        owner.value = list(owner.value)
        with self.assertRaises(ValueError):
            witness.validate()
        witness.close()

    def test_scalar_types_cannot_alias_python_equal_values(self):
        for original, changed in (
            (True, 1),
            (1, 1.0),
            (0.0, -0.0),
            (None, "None"),
            ("foo", {"scalar_type": "str", "value": "foo"}),
        ):
            owner = SimpleNamespace(value=original)
            witness = observe({"model": Node()}, configurations={"cfg": (owner, (("value",),))})
            owner.value = changed
            with self.assertRaises(ValueError):
                witness.validate()
            owner.value = original
            with self.assertRaises(ValueError):
                witness.validate()
            self.assertFalse(witness.summary()["valid"])
            witness.close()

    def test_native_dictionary_only_and_metadata_budgets(self):
        class DictionaryProperty:
            @property
            def __dict__(self):
                raise AssertionError("Instance dictionary property executed")

        with self.assertRaises(ValueError):
            observe({"model": DictionaryProperty()})
        for value in ("x" * 65537, [[0] * 100] * 100, ["x" * 65536] * 33):
            owner = SimpleNamespace(value=value)
            with self.assertRaises(ValueError):
                observe({"model": Node()}, configurations={"cfg": (owner, (("value",),))})

    def test_sources_and_read_error_identity(self):
        witness = observe({"model": Node()})
        error = OSError("source read failed")
        with mock.patch.object(runtime, "file_pin", side_effect=error):
            with self.assertRaises(OSError) as actual:
                witness.validate()
            self.assertIs(actual.exception, error)
        witness.close()
        witness = observe({"model": Node()})
        original = runtime.file_pin

        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            result["sha256"] = "0" * 64
            return result

        with (
            mock.patch.object(runtime, "file_pin", side_effect=changed),
            self.assertRaises(ValueError),
        ):
            witness.validate()
        witness.close()

    def test_library_binding_replacement_rejects(self):
        libraries = {"cache": library}
        witness = observe({"model": Node()}, libraries=libraries)
        libraries["cache"] = wrapper(library)
        with self.assertRaises(ValueError):
            witness.validate()
        witness.close()

    def test_partial_data_and_closure_data_revalidate(self):
        def closure(data):
            def forward(value):
                return data

            return forward

        for mode in ("partial", "closure"):
            data = {22}
            root = Node()
            root.forward = (
                wrapper(functools.partial(library, n=data)) if mode == "partial" else closure(data)
            )
            witness = observe({"model": root})
            witness.validate()
            data.add(23)
            with self.assertRaises(ValueError):
                witness.validate()
            witness.close()

    def test_unaccounted_module_hooks_and_compiled_callables_reject(self):
        for name in graph.HOOKS:
            root = Node()
            setattr(root, name, {})
            witness = observe({"model": root})
            getattr(root, name)["foreign"] = library
            with self.assertRaises(ValueError):
                witness.validate()
            witness.close()
        root = Node()
        root._compiled_call_impl = library
        with self.assertRaises(ValueError):
            observe({"model": root})

    def test_close_releases_private_references_and_rejects_revalidation(self):
        root = Node()
        reference = weakref.ref(root)
        witness = observe({"model": root})
        del root
        gc.collect()
        self.assertIsNotNone(reference())
        witness.close()
        witness.close()
        gc.collect()
        self.assertIsNone(reference())
        with self.assertRaises(ValueError):
            witness.validate()
        self.assertTrue(witness.summary()["source_pins"])

    def test_actual_torch_cpu_registered_graph_is_not_model_validation(self):
        import torch

        root = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU())
        rng = torch.get_rng_state().clone()
        values = [parameter.detach().clone() for parameter in root.parameters()]
        witness = observe({"small_cpu_module": root})
        try:
            result = witness.validate()
            self.assertEqual(len(result["nodes"]), 3)
            self.assertTrue(any(path.endswith("linear.py") for path in result["source_pins"]))
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip(root.parameters(), values, strict=True))
            )
            self.assertFalse(result["checkpoint_consumption_verified"])
        finally:
            witness.close()
        with self.assertRaises(ValueError):
            observe({"model": Node()}, libraries={"native_linear": torch.nn.functional.linear})


if __name__ == "__main__":
    unittest.main()
