import contextlib
import gc
import math
import random
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from types import ModuleType
from unittest import mock

from georeuse.experiments import baseline_native_bindings as native

ROOT = Path(__file__).resolve().parents[1]


def bindings():
    return {"math-sin": (math, "sin", math, ("sin",))}


def observe(values=None, expected=None):
    values = bindings() if values is None else values
    return native.capture_native_bindings(
        values,
        enabled=True,
        expected=native.native_binding_manifest(values) if expected is None else expected,
    )


@contextlib.contextmanager
def alias_module():
    module = ModuleType("georeuse_native_test_alias")
    module.__file__ = __file__
    module.alias = math.sin
    values = {"math-alias": (module, "alias", math, ("sin",))}
    with mock.patch.dict(sys.modules, {module.__name__: module}):
        yield module, values


class NativeBindingTests(unittest.TestCase):
    def test_disabled_does_not_inspect_inputs(self):
        class Poison:
            def __getattribute__(self, name):
                raise AssertionError("Disabled native witness inspected inputs")

        for enabled in (False, None):
            self.assertIsNone(
                native.capture_native_bindings(Poison(), enabled=enabled, expected=Poison())
            )

    def test_strict_opt_in(self):
        for enabled in (0, 1, [], "True"):
            with self.assertRaises(ValueError):
                native.capture_native_bindings(enabled=enabled)

    def test_actual_math_export_image_source_and_no_execution_rng(self):
        rng = random.getstate()
        before = vars(math).copy()
        witness = observe()
        try:
            record = witness.validate()
            self.assertEqual(vars(math), before)
            self.assertEqual(random.getstate(), rng)
            role = record["roles"]["math-sin"]
            self.assertEqual(role["callable"]["name"], "sin")
            self.assertEqual(role["image_file"]["path"], str(Path(math.__file__).resolve()))
            self.assertEqual(role["owner_file"], role["image_file"])
            for name in (
                "full_backend_verified",
                "stage1_exit_certified",
                "loaded_weight_state_verified",
                "transitive_native_dependencies_verified",
            ):
                self.assertFalse(record[name])
        finally:
            witness.close()

    def test_actual_export_alias_checks_same_defining_object(self):
        with alias_module() as (module, values):
            witness = observe(values)
            try:
                record = witness.validate()
                self.assertEqual(record["roles"]["math-alias"]["owner"], module.__name__)
                self.assertIs(module.alias, math.sin)
                self.assertIn(str(Path(__file__).resolve()), record["source_pins"])
            finally:
                witness.close()

    def test_mismatched_alias_does_not_get_called(self):
        with alias_module() as (module, values):
            calls = []
            module.alias = lambda value: calls.append(value)
            with self.assertRaisesRegex(ValueError, "defining-image"):
                observe(values)
            self.assertEqual(calls, [])

    def test_expected_manifest_mismatch_rejects(self):
        expected = native.native_binding_manifest(bindings())
        expected["roles"]["math-sin"]["callable"]["name"] = "cos"
        with self.assertRaises(ValueError):
            observe(expected=expected)

    def test_missing_role_and_duplicate_endpoint_reject(self):
        for values in ({}, {"one": bindings()["math-sin"], "two": bindings()["math-sin"]}):
            with self.assertRaises(ValueError):
                native.native_binding_manifest(values)

    def test_schema_rejects_unknown_owners_paths_and_roles(self):
        for values in (
            {"role": (object(), "sin", math, ("sin",))},
            {"role": (math, "sin", object(), ("sin",))},
            {"role": (math, "sin", math, ())},
            {"role": (math, "sin", math, ("sin",) * 17)},
            {"role": (math, "sin", math, ("missing",))},
            {"role": (math, "sin", math, ("sin", "missing"))},
            {"role": (math, "missing", math, ("sin",))},
            {None: (math, "sin", math, ("sin",))},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                native.native_binding_manifest(values)

    def test_registry_identity_rejects_without_repair(self):
        with alias_module() as (module, values):
            witness = observe(values)
            try:
                foreign = ModuleType(module.__name__)
                with mock.patch.dict(sys.modules, {module.__name__: foreign}):
                    with self.assertRaises(ValueError):
                        witness.validate()
                    self.assertIs(sys.modules[module.__name__], foreign)
                self.assertFalse(witness.summary()["valid"])
                with self.assertRaises(ValueError):
                    witness.validate()
            finally:
                witness.close()

    def test_export_replacement_latches_invalidity_no_repair(self):
        with alias_module() as (module, values):
            witness = observe(values)
            try:
                module.alias = math.cos
                with self.assertRaises(ValueError):
                    witness.validate()
                self.assertIs(module.alias, math.cos)
                module.alias = math.sin
                with self.assertRaises(ValueError):
                    witness.validate()
            finally:
                witness.close()

    def test_defining_image_replacement_detected_and_restored_only_by_test(self):
        witness = observe()
        try:
            with mock.patch.object(math, "sin", math.cos):
                with self.assertRaises(ValueError):
                    witness.validate()
                self.assertIs(math.sin, math.cos)
        finally:
            witness.close()

    def test_raw_lookup_does_not_invoke_module_getattr(self):
        with alias_module() as (module, values):

            def poison(name):
                raise AssertionError("Native witness called lazy module lookup")

            module.__getattr__ = poison
            values["math-alias"] = (module, "missing", math, ("sin",))
            with self.assertRaises(ValueError):
                native.native_binding_manifest(values)

    def test_extension_suffix_and_elf_magic_required(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            path = Path(directory) / ("fake" + native.EXTENSION_SUFFIXES[0])
            path.write_bytes(b"NOT ELF")
            with mock.patch.object(math, "__file__", str(path)):
                with self.assertRaisesRegex(ValueError, "ELF"):
                    native.native_binding_manifest(bindings())
            path = Path(directory) / "not-extension.py"
            path.write_bytes(b"\x7fELF")
            with mock.patch.object(math, "__file__", str(path)):
                with self.assertRaisesRegex(ValueError, "extension"):
                    native.native_binding_manifest(bindings())

    def test_missing_relative_or_nonstring_module_file_rejects(self):
        for filename in (None, "relative.so", Path(math.__file__)):
            with mock.patch.object(math, "__file__", filename):
                with self.assertRaises(ValueError):
                    native.native_binding_manifest(bindings())

    def test_one_streaming_hash_per_unique_file_no_read_bytes(self):
        original = native.file_pin
        calls = []

        def pin(path, root):
            calls.append(str(Path(path).resolve()))
            return original(path, root)

        with (
            mock.patch.object(native, "file_pin", pin),
            mock.patch.object(
                Path, "read_bytes", side_effect=AssertionError("Native binaries must stream")
            ),
        ):
            record = native.native_binding_manifest(
                {
                    "sin": (math, "sin", math, ("sin",)),
                    "cos": (math, "cos", math, ("cos",)),
                }
            )
        self.assertEqual(calls.count(str(Path(math.__file__).resolve())), 1)
        self.assertTrue(record["source_pins"])

    def test_manifest_and_summary_are_private_copies(self):
        witness = observe()
        try:
            first = witness.summary()
            first["roles"].clear()
            first["errors"].append("foreign")
            self.assertTrue(witness.validate()["roles"])
            self.assertEqual(witness.summary()["errors"], [])
        finally:
            witness.close()

    def test_closed_observer_rejects_and_releases_module_references(self):
        with alias_module() as (module, values):
            ref = weakref.ref(module)
            witness = observe(values)
            witness.close()
            witness.close()
            self.assertIsNone(witness._bindings)
            self.assertIsNone(witness._identities)
            with self.assertRaises(ValueError):
                witness.validate()
            sys.modules.pop(module.__name__)
            values.clear()
            del module
            gc.collect()
            # The context manager still owns its temporary module, not the witness.
            self.assertIsNotNone(ref())
        gc.collect()
        self.assertIsNone(ref())

    def test_native_descriptors_and_class_constructor_metadata(self):
        for value, name in ((str.join, "str.join"), (str.__repr__, "str.__repr__"), (str, "str")):
            identities = []
            metadata = native._native_name(value, identities)
            self.assertEqual(metadata["name"], name)
            self.assertTrue(identities)

        class PythonClass:
            pass

        with self.assertRaises(ValueError):
            native._native_name(PythonClass, [])

    def test_actual_cpu_torch_exports_rng_and_cuda_untouched(self):
        import torch
        import torch.nn.functional as functional

        values = {
            "torch-linear": (functional, "linear", torch._C, ("_nn", "linear")),
            "torch-sdpa": (
                functional,
                "scaled_dot_product_attention",
                torch._C,
                ("_nn", "scaled_dot_product_attention"),
            ),
        }
        rng = torch.random.get_rng_state().clone()
        initialized = torch.cuda.is_initialized()
        witness = observe(values)
        try:
            record = witness.validate()
            self.assertEqual(set(record["roles"]), set(values))
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertEqual(torch.cuda.is_initialized(), initialized)
        finally:
            witness.close()


if __name__ == "__main__":
    unittest.main()
