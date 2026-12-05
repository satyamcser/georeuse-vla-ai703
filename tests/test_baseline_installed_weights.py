import copy
import hashlib
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_baseline_private_entry import fixture as private_fixture

from baselines.vla_cache import run_libero_private_baseline as private
from georeuse.experiments.baseline_installed_weights import (
    InstalledWeightReader,
    bfloat16_digest,
    compare_registered,
    installed_weight_reader,
    registered_state,
)
from georeuse.experiments.baseline_runtime_capture import (
    callable_source_pins,
    initialized_component_sources,
)


def fixture():
    module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    module.to(dtype=torch.bfloat16).eval()
    reference = {
        "tensors": {
            name: {
                "shape": list(value.shape),
                "declared_bfloat16_bytes_sha256": hashlib.sha256(
                    value.detach().reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
            for name, value in module.state_dict().items()
        }
    }
    return module, reference


class InstalledWeightsTests(unittest.TestCase):
    def test_default_off_never_touches_inputs(self):
        self.assertIsNone(installed_weight_reader(object(), enabled=False))
        self.assertIsNone(installed_weight_reader(object(), enabled=None))
        with self.assertRaises(ValueError):
            installed_weight_reader(enabled=1)

    def test_actual_cpu_torch_bytes_rng_versions_and_references_unchanged(self):
        module, reference = fixture()
        before = copy.deepcopy(reference)
        versions = [p._version for p in module.parameters()]
        rng, py_rng = torch.get_rng_state().clone(), random.getstate()
        result = compare_registered(module, reference, torch, "cpu")
        self.assertEqual(result["matched_entries"], 4)
        self.assertEqual(versions, [p._version for p in module.parameters()])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(py_rng, random.getstate())
        self.assertEqual(reference, before)

    def test_no_state_dict_callback_is_invoked(self):
        module, reference = fixture()
        module.state_dict = lambda: self.fail("No model callback allowed")
        called = []
        hook = module.register_state_dict_pre_hook(lambda *args: called.append(True))
        self.assertEqual(compare_registered(module, reference, torch, "cpu")["matched_entries"], 4)
        self.assertFalse(called)
        self.assertTrue(module._state_dict_pre_hooks)
        hook.remove()

    def test_changed_bytes_and_dtype_reject_without_repair(self):
        for change in ("bytes", "dtype"):
            module, reference = fixture()
            if change == "bytes":
                with torch.no_grad():
                    module[0].weight.add_(1)
            else:
                module.to(dtype=torch.float32)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_registered(module, reference, torch, "cpu")

    def test_names_shapes_and_empty_denominators_reject(self):
        for change in ("missing", "extra", "shape", "empty", "digest"):
            module, reference = fixture()
            rows = reference["tensors"]
            if change == "missing":
                rows.pop("0.bias")
            elif change == "extra":
                rows["foreign"] = rows["0.bias"]
            elif change == "shape":
                rows["0.bias"]["shape"] = [1, 2]
            elif change == "digest":
                rows["0.bias"]["declared_bfloat16_bytes_sha256"] = "x" * 64
            else:
                rows.clear()
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_registered(module, reference, torch, "cpu")

    def test_device_training_and_budget_reject(self):
        module, reference = fixture()
        with self.assertRaises(ValueError):
            compare_registered(module, reference, torch, "cuda:0")
        with self.assertRaises(ValueError):
            compare_registered(module, reference, torch, "cuda")
        module.train()
        with self.assertRaises(ValueError):
            compare_registered(module, reference, torch, "cpu")
        module.eval()
        with patch("georeuse.experiments.baseline_installed_weights.MAX_TOTAL_BYTES", 1):
            with self.assertRaises(ValueError):
                compare_registered(module, reference, torch, "cpu")

    def test_nonpersistent_buffers_excluded_persistent_buffers_required(self):
        module, reference = fixture()
        module.register_buffer("derived", torch.tensor([1.0]), persistent=False)
        self.assertEqual(compare_registered(module, reference, torch, "cpu")["matched_entries"], 4)
        module.register_buffer("saved", torch.tensor([1.0], dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError, "denominator"):
            compare_registered(module, reference, torch, "cpu")

    def test_alias_keys_preserved_and_cycles_rejected(self):
        module, _ = fixture()
        root = torch.nn.Module().eval()
        root.a, root.b = module, module
        state = registered_state(root, torch)
        self.assertIs(state["a.0.weight"], state["b.0.weight"])
        root.loop = root
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            registered_state(root, torch)

    def test_extra_state_rejects_without_callback(self):
        class Custom(torch.nn.Module):
            def get_extra_state(self):
                raise AssertionError("Never call")

        with self.assertRaisesRegex(ValueError, "extra state"):
            registered_state(Custom().eval(), torch)

    def test_chunk_digest_matches_independent_contiguous_bytes(self):
        value = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
        expected = hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
        with patch("georeuse.experiments.baseline_installed_weights.CHUNK", 4):
            self.assertEqual(bfloat16_digest(value, torch, "cpu"), expected)
        with self.assertRaises(ValueError):
            bfloat16_digest(value.T, torch, "cpu")

    def test_reader_original_tuple_repeated_reads_and_owned_release(self):
        modules, refs = zip(*(fixture() for _ in range(3)), strict=True)
        references = dict(zip(("model", "head", "proprio"), refs, strict=True))
        values, cfg = (*modules, None, object()), object()
        calls = []

        def reader(v, c):
            self.assertIs(v, values)
            self.assertIs(c, cfg)
            calls.append(True)
            return {__file__: "fake_fixture_source"}

        witness = InstalledWeightReader(reader, references, torch, "cpu")
        self.assertEqual(witness.read(values, cfg), witness.read(values, cfg))
        self.assertEqual(len(calls), 2)
        self.assertEqual(witness.summary()["reads"], 2)
        self.assertTrue(witness.summary()["installed_weight_bytes_verified"])
        self.assertFalse(witness.summary()["loader_consumption_verified"])
        self.assertFalse(witness.summary()["gpu_launch_authorized"])
        witness.close()
        self.assertIsNone(witness._roots)
        self.assertIsNone(witness._reader)
        with self.assertRaises(ValueError):
            witness.read(values, cfg)

    def test_original_reader_error_identity_and_failure_latch(self):
        error = RuntimeError("Original reader error")

        def reader(*args):
            raise error

        module, ref = fixture()
        witness = InstalledWeightReader(
            reader, dict.fromkeys(("model", "head", "proprio"), ref), torch, "cpu"
        )
        with self.assertRaises(RuntimeError) as caught:
            witness.read((module, module, module, None, object()), object())
        self.assertIs(caught.exception, error)
        self.assertFalse(witness.valid)
        with self.assertRaisesRegex(ValueError, "invalid"):
            witness.read((), None)

    def test_root_replacement_latches_failure_without_repair(self):
        module, ref = fixture()
        witness = InstalledWeightReader(
            lambda *args: {__file__: "fake"},
            dict.fromkeys(("model", "head", "proprio"), ref),
            torch,
            "cpu",
        )
        values = (module, module, module, None, object())
        witness.read(values, None)
        foreign, _ = fixture()
        with self.assertRaisesRegex(ValueError, "root identity"):
            witness.read((foreign, *values[1:]), None)
        self.assertFalse(witness.valid)


class InstalledPrivateConnectionTests(unittest.TestCase):
    def test_private_setup_binds_original_tuple_and_checks_before_queries(self):
        for cache in (False, True):
            for changed in (False, True):
                with self.subTest(cache=cache, changed=changed), private_fixture(cache) as f:
                    modules, refs = zip(*(fixture() for _ in range(3)), strict=True)
                    values = (*modules, None, f.values[4])
                    cfg = SimpleNamespace(**f.config, pretrained_checkpoint=f.checkpoint)

                    def initialize_model(cfg, _values=values):
                        f.init(cfg)
                        return _values

                    def reader(actual, cfg, _values=values):
                        self.assertIs(actual, _values)
                        return initialized_component_sources(actual)["source_pins"]

                    f.f.upstream.initialize_model = initialize_model
                    references = dict(zip(("model", "head", "proprio"), refs, strict=True))
                    witness = InstalledWeightReader(reader, references, torch, "cpu")
                    pins = {
                        **initialized_component_sources(values)["source_pins"],
                        **callable_source_pins(InstalledWeightReader, compare_registered),
                    }
                    controller = private.PrivateSetup(
                        f.f.upstream,
                        f.prepared,
                        f.model_sources,
                        f.endpoints,
                        f.requirements,
                        witness.read,
                        private.private_source_pins(f.f.upstream, f.endpoints, witness.read),
                        pins,
                        f.config,
                        f.f.root,
                    )
                    try:
                        self.assertIs(f.f.upstream.initialize_model(cfg), values)
                        if changed:
                            with torch.no_grad():
                                modules[0][0].weight.add_(1)
                            with self.assertRaisesRegex(ValueError, "bytes differ"):
                                controller.sources()
                            self.assertFalse(controller.valid)
                            self.assertFalse(witness.valid)
                        else:
                            self.assertEqual(controller.sources(), pins)
                            self.assertTrue(witness.summary()["installed_weight_bytes_verified"])
                            self.assertFalse(witness.summary()["loader_consumption_verified"])
                        self.assertEqual(f.counts["init"], 1)
                        self.assertEqual(f.counts["load"], 1)
                        self.assertEqual(f.f.counters["actions"], 0)
                    finally:
                        controller.close()
                        witness.close()
                    self.assertIs(f.f.upstream.initialize_model, initialize_model)
                    self.assertIs(f.loader.load_file, f.original_loader)


if __name__ == "__main__":
    unittest.main()
