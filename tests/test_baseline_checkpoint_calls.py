import __future__

import ast
import gc
import hashlib
import random
import unittest
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from georeuse.experiments import baseline_checkpoint_calls as calls
from georeuse.experiments import baseline_runtime_capture as runtime
from georeuse.experiments.baseline_checkpoint_layout import ROOTS

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = next(root for root in ROOTS if ROOT.is_relative_to(root))
ALLOWED = str(ROOT / "artifacts" / "FAKE-loader-contract" / "model.safetensors")


def loader(checkpoint_file, *, weights_only=True):
    return checkpoint_file


def fixture(error=None):
    result = object()
    counts = {"calls": 0}

    def load(checkpoint_file, *, weights_only=True):
        counts["calls"] += 1
        if error is not None:
            raise error
        return result

    owner = ModuleType("FAKE CPU loader")
    owner.load = load
    return SimpleNamespace(owner=owner, result=result, counts=counts, original=load)


def install(f, requirements=None):
    endpoints = {"shard": (f.owner, "load", "checkpoint_file")}
    return calls.install_checkpoint_calls(
        endpoints,
        enabled=True,
        requirements={"shard": {ALLOWED: (1, 1)}} if requirements is None else requirements,
        root=PROJECT_ROOT,
        expected_sources=calls.loader_source_pins(endpoints),
    )


def compiled_function(relative, expected_sha, name, namespace, *, historical=False):
    if ROOT == PROJECT_ROOT:
        folder = (
            "decoder_capture_loaded_sources_20261010"
            if historical
            else "baseline_loader_sources_20261011"
        )
        path = ROOT / "artifacts" / "remote" / folder / relative
    else:
        path = PROJECT_ROOT / relative
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha:
        raise ValueError("Exact loader source changed before AST control")
    tree = ast.parse(content, filename=str(path))
    node = next(
        item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name
    )
    code = compile(
        ast.Module(body=[node], type_ignores=[]),
        str(path),
        "exec",
        __future__.annotations.compiler_flag,
    )
    exec(code, namespace)
    return namespace[name]


class CheckpointCallTests(unittest.TestCase):
    def test_default_no_op_and_explicit_boolean(self):
        class Poison:
            def __getattribute__(self, name):
                raise AssertionError("Disabled capture inspected inputs")

        for enabled in (False, None):
            self.assertIsNone(calls.install_checkpoint_calls(Poison(), enabled=enabled))
        for enabled in (0, 1, "yes", []):
            with self.assertRaises(ValueError):
                calls.install_checkpoint_calls(enabled=enabled)

    def test_one_original_return_config_kwargs_and_rng(self):
        f = fixture()
        capture = install(f)
        rng = random.getstate()
        try:
            self.assertIs(f.owner.load(ALLOWED, weights_only=False), f.result)
            report = capture.validate()
            self.assertEqual(report["counts"], {"shard": {ALLOWED: 1}})
            self.assertEqual(f.counts["calls"], 1)
            self.assertEqual(random.getstate(), rng)
            self.assertFalse(report["checkpoint_consumption_verified"])
            self.assertFalse(report["loaded_weight_state_verified"])
            self.assertTrue(report["call_associations_valid"])
        finally:
            capture.close()
        self.assertIs(f.owner.load, f.original)

    def test_missing_sources_reject_before_hooks(self):
        f = fixture()
        endpoints = {"shard": (f.owner, "load", "checkpoint_file")}
        with self.assertRaises(ValueError):
            calls.install_checkpoint_calls(
                endpoints,
                enabled=True,
                root=PROJECT_ROOT,
                requirements={"shard": {ALLOWED: (1, 1)}},
                expected_sources={},
            )
        self.assertIs(f.owner.load, f.original)
        self.assertEqual(f.counts["calls"], 0)

    def test_bad_schema_and_duplicate_endpoints_reject(self):
        f = fixture()
        for bounds in ((0, 1), (1, True), (2, 1), (1, 65), [1, 1]):
            with self.assertRaises(ValueError):
                install(f, {"shard": {ALLOWED: bounds}})
        with self.assertRaises(ValueError):
            install(f, {"wrong_role": {ALLOWED: (1, 1)}})
        with self.assertRaises(ValueError):
            calls.loader_source_pins(
                {
                    "one": (f.owner, "load", "checkpoint_file"),
                    "two": (f.owner, "load", "checkpoint_file"),
                }
            )
        with self.assertRaises(ValueError):
            calls.loader_source_pins({"one": (f.owner, "load", "not_a_parameter")})

        class Poison:
            def __deepcopy__(self, memo):
                raise AssertionError("Unknown requirement was copied")

        with self.assertRaises(ValueError):
            install(f, {"shard": {ALLOWED: Poison()}})

    def test_properties_and_descriptor_subclasses_not_executed(self):
        class PropertyOwner:
            @property
            def load(self):
                raise AssertionError("Descriptor executed")

        class UnknownStatic(staticmethod):
            pass

        class StaticOwner:
            load = UnknownStatic(loader)

        for owner in (PropertyOwner, StaticOwner):
            with self.assertRaises(ValueError):
                calls.loader_source_pins({"bad": (owner, "load", "checkpoint_file")})

    def test_foreign_or_relative_requirements_reject(self):
        f = fixture()
        for path in ("relative.safetensors", "/tmp/unapproved-checkpoint", ALLOWED + "/../file"):
            with self.assertRaises(ValueError):
                install(f, {"shard": {path: (1, 1)}})

    def test_keyword_path_and_path_object(self):
        for argument in (ALLOWED, Path(ALLOWED)):
            f = fixture()
            capture = install(f)
            f.owner.load(checkpoint_file=argument)
            self.assertEqual(capture.validate()["events"][0]["path"], ALLOWED)
            capture.close()

    def test_argument_failure_does_not_change_original_result(self):
        f = fixture()
        capture = install(f)
        self.assertIs(f.owner.load("/tmp/unplanned FAKE path"), f.result)
        self.assertEqual(f.counts["calls"], 1)
        self.assertFalse(capture.valid)
        with self.assertRaises(ValueError):
            capture.validate()
        capture.close()

    def test_original_exception_and_binding_error_identity(self):
        for error in (RuntimeError("load"), KeyboardInterrupt("load")):
            f = fixture(error)
            capture = install(f)
            with self.assertRaises(type(error)) as actual:
                f.owner.load(ALLOWED)
            self.assertIs(actual.exception, error)
            self.assertEqual(capture.summary()["events"][0]["error_type"], type(error).__name__)
            capture.close()
        f = fixture()
        capture = install(f)
        with self.assertRaises(TypeError) as actual:
            f.owner.load()
        self.assertIn("checkpoint_file", str(actual.exception))
        self.assertEqual(f.counts["calls"], 0)
        capture.close()

    def test_predeclared_counts_all_paths_and_unrecorded_denominator(self):
        f = fixture()
        other = ALLOWED + ".other"
        capture = install(f, {"shard": {ALLOWED: (1, 2), other: (1, 1)}})
        f.owner.load(ALLOWED)
        f.owner.load(ALLOWED)
        f.owner.load(other)
        self.assertEqual(capture.validate()["observed_calls"], 3)
        f.owner.load(other)
        self.assertEqual(capture.summary()["unrecorded_calls"], 1)
        self.assertEqual(capture.summary()["observed_calls"], 4)
        self.assertEqual(f.counts["calls"], 4)
        with self.assertRaises(ValueError):
            capture.validate()
        capture.close()

    def test_missing_calls_latch_invalid(self):
        f = fixture()
        capture = install(f)
        with self.assertRaises(ValueError):
            capture.validate()
        f.owner.load(ALLOWED)
        with self.assertRaises(ValueError):
            capture.validate()
        capture.close()

    def test_unplanned_duplicate_count_preserves_denominator_and_result(self):
        f = fixture()
        capture = install(f, {"shard": {ALLOWED: (1, 1), ALLOWED + ".missing": (1, 1)}})
        f.owner.load(ALLOWED)
        f.owner.load(ALLOWED)
        with self.assertRaises(ValueError):
            capture.validate()
        self.assertEqual(capture.summary()["observed_calls"], 2)
        self.assertEqual(f.counts["calls"], 2)
        capture.close()

    def test_record_and_error_budgets_do_not_drop_original_calls(self):
        f = fixture()
        capture = install(f)
        for _ in range(300):
            self.assertIs(f.owner.load(ALLOWED), f.result)
        report = capture.summary()
        self.assertEqual(f.counts["calls"], 300)
        self.assertEqual(report["observed_calls"], 300)
        self.assertEqual(report["unrecorded_calls"], 299)
        self.assertEqual(len(report["events"]), 1)
        self.assertEqual(len(report["errors"]), 256)
        self.assertEqual(report["error_count"], 299)
        capture.close()

    def test_repeated_setup_reentry_retains_original_order(self):
        owner = ModuleType("FAKE reentrant loader")
        marker = []

        def load(checkpoint_file, depth=1):
            marker.append(depth)
            if depth:
                return owner.load(checkpoint_file, depth - 1)
            return marker

        owner.load = load
        capture = install(SimpleNamespace(owner=owner), {"shard": {ALLOWED: (2, 2)}})
        self.assertIs(owner.load(ALLOWED), marker)
        self.assertEqual(marker, [1, 0])
        self.assertEqual(len(capture.validate()["events"]), 2)
        capture.close()

    def test_restoration_failure_preserves_other_hooks_and_original_error(self):
        restore_error = RuntimeError("restore second")
        block = {"restore": False}

        class Meta(type):
            def __setattr__(cls, name, value):
                if name == "second" and block["restore"] and value is original_second:
                    raise restore_error
                super().__setattr__(name, value)

        class Owner(metaclass=Meta):
            first = staticmethod(loader)
            second = staticmethod(loader)

        original_first, original_second = vars(Owner)["first"], vars(Owner)["second"]
        endpoints = {name: (Owner, name, "checkpoint_file") for name in ("first", "second")}
        capture = calls.install_checkpoint_calls(
            endpoints,
            enabled=True,
            requirements={name: {ALLOWED: (1, 1)} for name in endpoints},
            root=PROJECT_ROOT,
            expected_sources=calls.loader_source_pins(endpoints),
        )
        block["restore"] = True
        with self.assertRaises(RuntimeError) as actual:
            capture.close()
        self.assertIs(actual.exception, restore_error)
        self.assertIs(vars(Owner)["first"], original_first)
        self.assertFalse(capture.valid)
        self.assertTrue(capture.closed)
        self.assertEqual(Owner.second(ALLOWED), ALLOWED)
        block["restore"] = False
        Owner.second = original_second

    def test_duplicate_observer_foreign_replacement_and_deletion(self):
        for mode in ("replace", "delete"):
            f = fixture()
            capture = install(f)
            with self.assertRaises(ValueError):
                install(f)
            if mode == "replace":
                f.owner.load = loader
            else:
                del f.owner.load
            with self.assertRaises(ValueError):
                capture.validate()
            capture.close()
            if mode == "replace":
                self.assertIs(f.owner.load, loader)
            else:
                self.assertFalse(hasattr(f.owner, "load"))

    def test_classmethod_staticmethod_and_inherited_rollback(self):
        class Parent:
            @classmethod
            def model(cls, checkpoint_file):
                return cls, checkpoint_file

            @staticmethod
            def processor(checkpoint_file):
                return checkpoint_file

        class Child(Parent):
            pass

        endpoints = {
            "model": (Child, "model", "checkpoint_file"),
            "processor": (Child, "processor", "checkpoint_file"),
        }
        before = dict(vars(Child))
        capture = calls.install_checkpoint_calls(
            endpoints,
            enabled=True,
            requirements={role: {ALLOWED: (1, 1)} for role in endpoints},
            root=PROJECT_ROOT,
            expected_sources=calls.loader_source_pins(endpoints),
        )
        self.assertEqual(Child.model(ALLOWED), (Child, ALLOWED))
        self.assertEqual(Child.processor(ALLOWED), ALLOWED)
        capture.validate()
        capture.close()
        self.assertEqual(dict(vars(Child)), before)

    def test_normal_instance_method_not_rebound(self):
        class Consumer:
            def load(self, checkpoint_file):
                return self, checkpoint_file

        value = Consumer()
        endpoints = {"consumer": (Consumer, "load", "checkpoint_file")}
        original = Consumer.load
        capture = calls.install_checkpoint_calls(
            endpoints,
            enabled=True,
            requirements={"consumer": {ALLOWED: (1, 1)}},
            root=PROJECT_ROOT,
            expected_sources=calls.loader_source_pins(endpoints),
        )
        self.assertEqual(value.load(ALLOWED), (value, ALLOWED))
        capture.validate()
        capture.close()
        self.assertIs(Consumer.load, original)

    def test_same_file_original_code_reassignment_reject(self):
        f = fixture()
        capture = install(f)
        original_code = f.original.__code__

        def alternate(error, counts, result):
            def load(checkpoint_file, *, weights_only=True):
                return error, counts, result

            return load

        try:
            f.owner.load(ALLOWED)
            f.original.__code__ = alternate(None, {}, None).__code__
            with self.assertRaises(ValueError):
                capture.validate()
        finally:
            f.original.__code__ = original_code
            capture.close()

    def test_read_error_identity_summary_copy_closed_alias_and_reference_release(self):
        f = fixture()
        owner_ref = weakref.ref(f.owner)
        capture = install(f)
        alias = f.owner.load
        f.owner.load(ALLOWED)
        report = capture.summary()
        report["events"].clear()
        self.assertEqual(len(capture.summary()["events"]), 1)
        error = OSError("source failure")
        with (
            mock.patch.object(runtime, "file_pin", side_effect=error),
            self.assertRaises(OSError) as actual,
        ):
            capture.validate()
        self.assertIs(actual.exception, error)
        capture.close()
        capture.close()
        before = f.counts["calls"]
        self.assertIs(alias(ALLOWED), f.result)
        self.assertEqual(f.counts["calls"], before + 1)
        del f
        gc.collect()
        self.assertIsNone(owner_ref())

    def test_active_close_reject_and_preserve_original_error(self):
        holder = {}
        owner = ModuleType("FAKE active loader")

        def load(checkpoint_file):
            holder["capture"].close()

        owner.load = load
        f = SimpleNamespace(owner=owner)
        capture = install(f)
        holder["capture"] = capture
        with self.assertRaises(ValueError):
            owner.load(ALLOWED)
        self.assertFalse(capture.closed)
        capture.close()

    def test_installation_failure_rolls_back_only_owned_hooks(self):
        error = RuntimeError("partial assignment")

        class PartialMeta(type):
            def __setattr__(cls, name, value):
                super().__setattr__(name, value)
                function = value.__func__ if isinstance(value, staticmethod) else value
                if name == "second" and getattr(function, "_georeuse_checkpoint_call", False):
                    raise error

        class Owner(metaclass=PartialMeta):
            first = staticmethod(loader)
            second = staticmethod(loader)

        endpoints = {name: (Owner, name, "checkpoint_file") for name in ("first", "second")}
        before = {name: vars(Owner)[name] for name in ("first", "second")}
        with self.assertRaises(RuntimeError) as actual:
            calls.install_checkpoint_calls(
                endpoints,
                enabled=True,
                requirements={name: {ALLOWED: (1, 1)} for name in endpoints},
                root=PROJECT_ROOT,
                expected_sources=calls.loader_source_pins(endpoints),
            )
        self.assertIs(actual.exception, error)
        self.assertTrue(all(vars(Owner)[name] is value for name, value in before.items()))

    def test_exact_hf_safetensors_loader_ast_with_fake_backend(self):
        result = {"FAKE-weight": object()}
        seen = []

        class FakeOpen:
            def __init__(self, filename, framework):
                seen.append((filename, framework))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def metadata(self):
                return {"format": "pt"}

        def safe_load_file(filename):
            seen.append(filename)
            return result

        module = ModuleType("FAKE exact HF loader control")
        module.safe_load_file = safe_load_file
        namespace = module.__dict__
        namespace.update(safe_open=FakeOpen, is_safetensors_available=lambda: True)
        module.load = compiled_function(
            "envs/micromamba/envs/openvla-oft-vla-cache/lib/python3.10/site-packages/transformers/modeling_utils.py",
            "69b79e56cce5493cd8f474c4a0a5c27a7d1b650a554b4abd48a3e5cf72db0b86",
            "load_state_dict",
            namespace,
        )
        endpoints = {
            "hf_shard": (module, "load", "checkpoint_file"),
            "safe_shard": (module, "safe_load_file", "filename"),
        }
        capture = calls.install_checkpoint_calls(
            endpoints,
            enabled=True,
            requirements={role: {ALLOWED: (1, 1)} for role in endpoints},
            root=PROJECT_ROOT,
            expected_sources=calls.loader_source_pins(endpoints),
        )
        try:
            self.assertIs(module.load(ALLOWED), result)
            self.assertEqual(seen, [(ALLOWED, "pt"), ALLOWED])
            report = capture.validate()
            self.assertEqual(
                [event["role"] for event in report["events"]], ["hf_shard", "safe_shard"]
            )
            self.assertFalse(report["loaded_weight_state_verified"])
        finally:
            capture.close()

    def test_exact_get_processor_ast_with_fake_factory(self):
        result = object()
        seen = []

        class FakeAuto:
            @classmethod
            def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
                seen.append((pretrained_model_name_or_path, kwargs))
                return result

        cfg = SimpleNamespace(pretrained_checkpoint=str(Path(ALLOWED).parent))
        before = dict(vars(cfg))
        namespace = {"AutoProcessor": FakeAuto}
        get_processor = compiled_function(
            "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/experiments/robot/openvla_utils.py",
            "0ee61ce0eb79f9a661ec4a99454878d8842cc0d6d62fb00c4b2ba5de4573631c",
            "get_processor",
            namespace,
            historical=True,
        )
        endpoints = {"processor": (FakeAuto, "from_pretrained", "pretrained_model_name_or_path")}
        original = vars(FakeAuto)["from_pretrained"]
        capture = calls.install_checkpoint_calls(
            endpoints,
            enabled=True,
            requirements={"processor": {cfg.pretrained_checkpoint: (1, 1)}},
            root=PROJECT_ROOT,
            expected_sources=calls.loader_source_pins(endpoints),
        )
        try:
            self.assertIs(get_processor(cfg), result)
            self.assertEqual(seen, [(cfg.pretrained_checkpoint, {"trust_remote_code": True})])
            self.assertEqual(vars(cfg), before)
            capture.validate()
        finally:
            capture.close()
        self.assertIs(vars(FakeAuto)["from_pretrained"], original)

    def test_exact_component_loader_ast_preserves_weight_object_associations(self):
        weights = {"module.first": object(), "second": object()}
        original_weights = dict(weights)
        seen = []
        fake_torch = ModuleType("FAKE Torch load only")

        def load(checkpoint_path, *, weights_only):
            seen.append((checkpoint_path, weights_only))
            return weights

        fake_torch.load = load
        module = ModuleType("FAKE exact component loader")
        module.__dict__["torch"] = fake_torch
        module.component = compiled_function(
            "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/experiments/robot/openvla_utils.py",
            "0ee61ce0eb79f9a661ec4a99454878d8842cc0d6d62fb00c4b2ba5de4573631c",
            "load_component_state_dict",
            module.__dict__,
            historical=True,
        )
        endpoints = {
            "component": (module, "component", "checkpoint_path"),
            "torch": (fake_torch, "load", "checkpoint_path"),
        }
        capture = calls.install_checkpoint_calls(
            endpoints,
            enabled=True,
            requirements={role: {ALLOWED: (1, 1)} for role in endpoints},
            root=PROJECT_ROOT,
            expected_sources=calls.loader_source_pins(endpoints),
        )
        try:
            actual = module.component(ALLOWED)
            self.assertEqual(set(actual), {"first", "second"})
            self.assertIs(actual["first"], weights["module.first"])
            self.assertIs(actual["second"], weights["second"])
            self.assertEqual(weights, original_weights)
            self.assertEqual(seen, [(ALLOWED, True)])
            self.assertEqual(capture.validate()["observed_calls"], 2)
        finally:
            capture.close()


if __name__ == "__main__":
    unittest.main()
