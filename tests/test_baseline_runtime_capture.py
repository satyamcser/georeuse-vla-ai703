import __future__

import ast
import functools
import gc
import hashlib
import random
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from georeuse.experiments import baseline_runtime_capture as runtime

ROOT = Path(__file__).resolve().parents[1]


class FakeModel:
    def forward(self, value):
        return value

    def predict_action(self, value):
        return value


class FakeProcessor:
    def __call__(self, value):
        return value


class FakeFeaturizer:
    def get_intermediate_layers(self, value, n):
        raise AssertionError("Source inspection must not execute a featurizer")


def fixture(error=None):
    values = (FakeModel(), FakeModel(), FakeModel(), None, FakeProcessor())
    counts = {"calls": 0}
    cfg = SimpleNamespace(checkpoint="FAKE CPU-only", use_vla_cache=False)

    def initialize_model(cfg):
        counts["calls"] += 1
        if error is not None:
            raise error
        return values

    upstream = SimpleNamespace(initialize_model=initialize_model)
    return SimpleNamespace(
        upstream=upstream, original=initialize_model, values=values, counts=counts, cfg=cfg
    )


def install(f):
    return runtime.install_baseline_runtime_capture(
        f.upstream, enabled=True, expected_sources=runtime.initialization_source_pins(f.upstream)
    )


class BaselineRuntimeCaptureTests(unittest.TestCase):
    def test_initialized_returns_original_references_after_revalidation_only(self):
        f = fixture()
        capture = install(f)
        with self.assertRaises(ValueError):
            capture.initialized()
        try:
            f.upstream.initialize_model(f.cfg)
            values, cfg = capture.initialized()
            self.assertIs(values, f.values)
            self.assertIs(cfg, f.cfg)
            self.assertEqual(f.counts["calls"], 1)
        finally:
            capture.close()
        with self.assertRaises(ValueError):
            capture.initialized()

    def test_initialized_rejects_foreign_method_without_exposing_references(self):
        f = fixture()
        capture = install(f)
        try:
            f.upstream.initialize_model(f.cfg)
            f.values[0].forward = lambda value: value
            with self.assertRaises(ValueError):
                capture.initialized()
        finally:
            capture.close()

    def test_default_disabled_has_no_inspection(self):
        class Poison:
            def __getattribute__(self, name):
                raise AssertionError("Disabled observation inspected an input")

        for enabled in (False, None):
            self.assertIsNone(
                runtime.install_baseline_runtime_capture(
                    Poison(), enabled=enabled, expected_sources=Poison()
                )
            )

    def test_nonboolean_opt_in_rejects(self):
        for enabled in (0, 1, [], "true"):
            with self.subTest(enabled=enabled), self.assertRaises(ValueError):
                runtime.install_baseline_runtime_capture(enabled=enabled)

    def test_wrong_sources_reject_before_assignment_or_initialization(self):
        f = fixture()
        with self.assertRaises(ValueError):
            runtime.install_baseline_runtime_capture(f.upstream, enabled=True, expected_sources={})
        self.assertIs(f.upstream.initialize_model, f.original)
        self.assertEqual(f.counts["calls"], 0)

    def test_exact_tuple_objects_config_rng_and_one_original_call(self):
        f = fixture()
        config = vars(f.cfg).copy()
        rng = random.getstate()
        capture = install(f)
        try:
            actual = f.upstream.initialize_model(f.cfg)
            self.assertIs(actual, f.values)
            self.assertIs(capture._components, f.values)
            self.assertIs(capture._cfg, f.cfg)
            self.assertEqual(f.counts["calls"], 1)
            self.assertEqual(vars(f.cfg), config)
            self.assertEqual(random.getstate(), rng)
            self.assertTrue(capture.sources())
            record = capture.summary()
            self.assertTrue(record["valid"])
            self.assertFalse(record["checkpoint_consumption_verified"])
            self.assertFalse(record["full_backend_verified"])
            self.assertEqual(record["components"]["scope"], "initialized_component_roots_only")
        finally:
            capture.close()
        self.assertIs(f.upstream.initialize_model, f.original)
        self.assertIsNone(capture._components)

    def test_keyword_cfg_and_private_summary_copy(self):
        f = fixture()
        capture = install(f)
        try:
            self.assertIs(f.upstream.initialize_model(cfg=f.cfg), f.values)
            record = capture.summary()
            record["errors"].append("foreign")
            record["components"]["source_pins"].clear()
            self.assertEqual(capture.summary()["errors"], [])
            self.assertTrue(capture.sources())
        finally:
            capture.close()

    def test_reading_sources_does_not_reinitialize(self):
        f = fixture()
        capture = install(f)
        try:
            f.upstream.initialize_model(f.cfg)
            first = capture.sources()
            first.clear()
            self.assertTrue(capture.sources())
            self.assertEqual(f.counts["calls"], 1)
        finally:
            capture.close()

    def test_original_exception_identity(self):
        for error in (RuntimeError("model setup"), KeyboardInterrupt("interrupt")):
            with self.subTest(error=type(error).__name__):
                f = fixture(error)
                capture = install(f)
                try:
                    with self.assertRaises(type(error)) as actual:
                        f.upstream.initialize_model(f.cfg)
                    self.assertIs(actual.exception, error)
                    self.assertFalse(capture.valid)
                    with self.assertRaises(ValueError):
                        capture.sources()
                finally:
                    capture.close()

    def test_missing_or_wrong_component_shapes_keep_original_return(self):
        for values in ((None,) * 5, [FakeModel()] * 5, (FakeModel(),)):
            with self.subTest(kind=type(values).__name__):
                upstream = SimpleNamespace(initialize_model=lambda cfg, _values=values: _values)
                f = SimpleNamespace(upstream=upstream)
                capture = install(f)
                try:
                    self.assertIs(upstream.initialize_model(object()), values)
                    self.assertFalse(capture.valid)
                    with self.assertRaises(ValueError):
                        capture.sources()
                finally:
                    capture.close()

    def test_repeated_initialization_preserves_calls_but_invalidates_evidence(self):
        f = fixture()
        capture = install(f)
        try:
            for _ in range(2):
                self.assertIs(f.upstream.initialize_model(f.cfg), f.values)
            self.assertEqual(f.counts["calls"], 2)
            with self.assertRaises(ValueError):
                capture.sources()
            self.assertIn("Repeated initialization", capture.errors)
        finally:
            capture.close()

    def test_sources_before_initialization_reject(self):
        f = fixture()
        capture = install(f)
        try:
            with self.assertRaises(ValueError):
                capture.sources()
        finally:
            capture.close()

    def test_duplicate_install_rejects_and_preserves_first_owner(self):
        f = fixture()
        capture = install(f)
        wrapper = f.upstream.initialize_model
        try:
            with self.assertRaises(ValueError):
                install(f)
            self.assertIs(f.upstream.initialize_model, wrapper)
        finally:
            capture.close()

    def test_foreign_hook_replacement_or_deletion_is_not_restored(self):
        for deletion in (False, True):
            f = fixture()
            capture = install(f)
            f.upstream.initialize_model(f.cfg)

            def foreign(cfg):
                return None

            if deletion:
                del f.upstream.initialize_model
            else:
                f.upstream.initialize_model = foreign
            with self.assertRaises(ValueError):
                capture.sources()
            capture.close()
            if deletion:
                self.assertFalse(hasattr(f.upstream, "initialize_model"))
            else:
                self.assertIs(f.upstream.initialize_model, foreign)
            self.assertFalse(capture.valid)

    def test_closed_alias_passthrough_and_idempotent_close(self):
        f = fixture()
        capture = install(f)
        alias = f.upstream.initialize_model
        capture.close()
        capture.close()
        self.assertIs(alias(f.cfg), f.values)
        self.assertEqual(capture.calls, 0)
        self.assertEqual(f.counts["calls"], 1)
        with self.assertRaises(ValueError):
            capture.sources()

    def test_close_during_original_call_rejects_without_changing_return(self):
        box = {}
        values = fixture().values

        def initialize_model(cfg):
            try:
                box["capture"].close()
            except ValueError:
                box["close_rejected"] = True
            else:
                raise AssertionError("Close was allowed during initialization")
            return values

        upstream = SimpleNamespace(initialize_model=initialize_model)
        capture = install(SimpleNamespace(upstream=upstream))
        box["capture"] = capture
        try:
            self.assertIs(upstream.initialize_model(object()), values)
            self.assertTrue(box["close_rejected"])
            self.assertFalse(capture.closed)
        finally:
            capture.close()

    def test_same_file_foreign_method_change_rejected_without_repair(self):
        f = fixture()
        capture = install(f)
        try:
            f.upstream.initialize_model(f.cfg)

            def foreign(value):
                return value

            f.values[0].forward = foreign
            with self.assertRaisesRegex(ValueError, "callable/code identity"):
                capture.sources()
            self.assertIs(f.values[0].forward, foreign)
        finally:
            capture.close()

    def test_same_file_original_code_replacement_rejected(self):
        f = fixture()
        capture = install(f)
        original_code = f.original.__code__

        try:
            f.upstream.initialize_model(f.cfg)
            # Keep the same three closure cells as the original initializer.
            template = fixture().original
            f.original.__code__ = template.__code__.replace(co_name="different_code")
            with self.assertRaisesRegex(ValueError, "callable/code identity"):
                capture.sources()
        finally:
            f.original.__code__ = original_code
            capture.close()

    def test_missing_cfg_binding_keeps_original_tuple_but_rejects_sources(self):
        values = fixture().values
        upstream = SimpleNamespace(initialize_model=lambda other: values)
        capture = install(SimpleNamespace(upstream=upstream))
        try:
            self.assertIs(upstream.initialize_model(object()), values)
            self.assertFalse(capture.valid)
            with self.assertRaises(ValueError):
                capture.sources()
        finally:
            capture.close()

    def test_partial_assignment_failure_restores_only_owned_hook(self):
        f = fixture()

        class RefusingUpstream:
            def __setattr__(self, name, value):
                object.__setattr__(self, name, value)
                if name == "initialize_model" and getattr(
                    value, "_georeuse_baseline_runtime", False
                ):
                    raise RuntimeError("Assignment failed after setting hook")

        upstream = RefusingUpstream()
        upstream.initialize_model = f.original
        with self.assertRaises(RuntimeError):
            install(SimpleNamespace(upstream=upstream))
        self.assertIs(upstream.initialize_model, f.original)
        self.assertEqual(f.counts["calls"], 0)

    def test_strong_model_reference_released_on_close(self):
        values = fixture().values
        reference = weakref.ref(values[0])
        box = {"values": values}
        del values

        def initialize_model(cfg):
            return box.pop("values")

        upstream = SimpleNamespace(initialize_model=initialize_model)
        capture = install(SimpleNamespace(upstream=upstream))
        upstream.initialize_model(object())
        gc.collect()
        self.assertIsNotNone(reference())
        capture.close()
        gc.collect()
        self.assertIsNone(reference())

    def test_reentrant_initialization_cannot_close_outer_active_call(self):
        f = fixture()
        box = {"calls": 0}

        def initialize_model(cfg):
            box["calls"] += 1
            if box["calls"] == 1:
                upstream.initialize_model(cfg)
                try:
                    box["capture"].close()
                except ValueError:
                    box["close_rejected"] = True
                else:
                    raise AssertionError("Outer initialization was still active")
            return f.values

        upstream = SimpleNamespace(initialize_model=initialize_model)
        capture = install(SimpleNamespace(upstream=upstream))
        box["capture"] = capture
        try:
            self.assertIs(upstream.initialize_model(f.cfg), f.values)
            self.assertTrue(box["close_rejected"])
            self.assertEqual(box["calls"], 2)
            self.assertFalse(capture.valid)
        finally:
            capture.close()

    def test_class_static_method_and_unsupported_root_descriptor(self):
        class StaticProcessor:
            @staticmethod
            def __call__(value):
                return value

        values = list(fixture().values)
        values[4] = StaticProcessor()
        result = runtime.initialized_component_sources(tuple(values))
        self.assertEqual(result["roles"]["processor"]["methods"], ["__call__"])

        class PropertyModel:
            @property
            def forward(self):
                raise AssertionError("Source inspection invoked a descriptor")

        values[0] = PropertyModel()
        with self.assertRaises(ValueError):
            runtime.initialized_component_sources(tuple(values))

    def test_source_file_hash_change_invalidates(self):
        f = fixture()
        capture = install(f)
        original_pin = runtime.file_pin

        def changed_pin(path, root):
            result = original_pin(path, root)
            result["sha256"] = "0" * 64
            return result

        try:
            f.upstream.initialize_model(f.cfg)
            with mock.patch.object(runtime, "file_pin", changed_pin):
                with self.assertRaises(ValueError):
                    capture.sources()
                self.assertFalse(capture.valid)
        finally:
            capture.close()

    def test_unsupported_builtin_callable_and_cyclic_wrapper_reject(self):
        with self.assertRaises(ValueError):
            runtime.callable_source_pins(len)

        def cyclic(value):
            return value

        cyclic.__wrapped__ = cyclic
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            runtime.callable_source_pins(cyclic)

    def test_actual_pinned_unpack_closure_partial_method_sources_without_execution(self):
        relative = Path(
            "cache/huggingface/modules/transformers_modules/"
            "openvla-7b-oft-finetuned-libero-spatial/modeling_prismatic.py"
        )
        path = (
            ROOT / "artifacts/remote/decoder_capture_loaded_sources_20261010" / relative
            if ROOT == Path("/home/satyam/Documents/AI.703")
            else ROOT.parent / relative
        )
        raw = path.read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "58011d78a27a1b44a8729052b5fd8e06c4dec79fe531e3c91ef91538ccdc1e3a",
        )
        node = next(
            node
            for node in ast.parse(raw).body
            if isinstance(node, ast.FunctionDef) and node.name == "unpack_tuple"
        )
        namespace = {}
        module = ast.Module(body=[node], type_ignores=[])
        exec(
            compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag),
            namespace,
        )
        wrapper = namespace["unpack_tuple"](
            functools.partial(FakeFeaturizer().get_intermediate_layers, n={22})
        )
        pins = runtime.callable_source_pins(wrapper)
        self.assertIn(str(path), pins)
        self.assertIn(str(Path(__file__).resolve()), pins)

    def test_actual_pinned_initializer_ast_original_order_and_return_identity(self):
        path = (
            ROOT / "artifacts/remote/pinned_run_libero_eval_temporal_audit_20261003.py"
            if ROOT == Path("/home/satyam/Documents/AI.703")
            else ROOT.parent
            / (
                "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/"
                "src/openvla-oft/experiments/robot/libero/run_libero_eval.py"
            )
        )
        raw = path.read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "b265b241a608138ce09a4426312fe6eb32a6327af2c1b45377677c6723ec1cf8",
        )
        node = next(
            node
            for node in ast.parse(raw).body
            if isinstance(node, ast.FunctionDef) and node.name == "initialize_model"
        )
        model = FakeModel()
        model.llm_dim = 4096
        head, proprio, processor = FakeModel(), FakeModel(), FakeProcessor()
        calls = []

        def get_model(cfg):
            calls.append("model")
            return model

        def get_proprio_projector(cfg, llm_dim, proprio_dim):
            calls.append(("proprio", llm_dim, proprio_dim))
            return proprio

        def get_action_head(cfg, llm_dim):
            calls.append(("head", llm_dim))
            return head

        def get_processor(cfg):
            calls.append("processor")
            return processor

        def check_unnorm_key(cfg, model):
            calls.append("unnorm")
            cfg.unnorm_key = "original-initializer-change"

        namespace = {
            "get_model": get_model,
            "get_proprio_projector": get_proprio_projector,
            "get_action_head": get_action_head,
            "get_processor": get_processor,
            "check_unnorm_key": check_unnorm_key,
        }
        module = ast.Module(body=[node], type_ignores=[])
        exec(
            compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag),
            namespace,
        )
        upstream = SimpleNamespace(initialize_model=namespace["initialize_model"])
        cfg = SimpleNamespace(
            use_proprio=True, use_l1_regression=True, use_diffusion=False, model_family="openvla"
        )
        capture = install(SimpleNamespace(upstream=upstream))
        try:
            values = upstream.initialize_model(cfg)
            self.assertIs(capture._components, values)
            for actual, expected in zip(
                values, (model, head, proprio, None, processor), strict=True
            ):
                self.assertIs(actual, expected)
            self.assertEqual(
                calls, ["model", ("proprio", 4096, 8), ("head", 4096), "processor", "unnorm"]
            )
            self.assertEqual(cfg.unnorm_key, "original-initializer-change")
            self.assertEqual(capture.calls, 1)
            self.assertTrue(capture.sources())
        finally:
            capture.close()

    def test_source_reader_error_invalidates_before_queries(self):
        f = fixture()
        capture = install(f)
        try:
            f.upstream.initialize_model(f.cfg)
            error = OSError("Source read failed")
            with mock.patch.object(runtime, "file_pin", side_effect=error):
                with self.assertRaises(OSError) as actual:
                    capture.sources()
            self.assertIs(actual.exception, error)
            self.assertFalse(capture.valid)
        finally:
            capture.close()


if __name__ == "__main__":
    unittest.main()
