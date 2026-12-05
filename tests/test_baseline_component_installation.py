import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from analysis.stage1_baseline_component_installation import compare_installed, install_cpu_component
from analysis.stage1_baseline_component_references import state_references
from analysis.stage1_baseline_input_audit import file_pin


class ComponentInstallationTests(unittest.TestCase):
    def fixture(self):
        state = {"weight": torch.tensor([[1.234567, -2.345678]]), "bias": torch.tensor([0.345678])}
        reference = state_references(state, torch)
        module = torch.nn.Linear(2, 1).to(dtype=torch.bfloat16)
        module.load_state_dict(state)
        return module, reference

    def test_actual_torch_float32_to_bfloat16_installation_matches(self):
        module, reference = self.fixture()
        versions = [p._version for p in module.parameters()]
        rng = torch.get_rng_state().clone()
        before = copy.deepcopy(reference)
        self.assertEqual(compare_installed(module, reference, torch)["matched_entries"], 2)
        self.assertEqual([p._version for p in module.parameters()], versions)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(reference, before)

    def test_changed_installed_bytes_reject(self):
        module, reference = self.fixture()
        with torch.no_grad():
            module.weight.add_(1)
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            compare_installed(module, reference, torch)

    def test_shape_dtype_and_cast_hash_reject(self):
        for change in ("shape", "dtype", "hash"):
            module, reference = self.fixture()
            if change == "shape":
                reference["tensors"]["weight"]["shape"] = [2, 1]
            elif change == "dtype":
                module.to(dtype=torch.float32)
            else:
                reference["tensors"]["weight"]["declared_cpu_bfloat16_bytes_sha256"] = "0" * 64
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_installed(module, reference, torch)

    def test_missing_extra_and_empty_reference_denominators_reject(self):
        for change in ("missing", "extra", "empty"):
            module, reference = self.fixture()
            if change == "missing":
                reference["tensors"].pop("bias")
            elif change == "extra":
                reference["tensors"]["extra"] = reference["tensors"]["bias"]
            else:
                reference["tensors"].clear()
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_installed(module, reference, torch)

    def test_state_dict_hooks_reject_without_running_or_removal(self):
        module, reference = self.fixture()
        called = []
        hook = module.register_state_dict_pre_hook(lambda *args: called.append(True))
        with self.assertRaisesRegex(ValueError, "hook-free"):
            compare_installed(module, reference, torch)
        self.assertFalse(called)
        self.assertTrue(module._state_dict_pre_hooks)
        hook.remove()

    def test_overridden_reader_rejects_before_call(self):
        class Changed(torch.nn.Linear):
            def state_dict(self, *args, **kwargs):
                raise AssertionError("Must never run")

        module, reference = self.fixture()
        changed = Changed(2, 1)
        with self.assertRaisesRegex(ValueError, "hook-free"):
            compare_installed(changed, reference, torch)

    def test_actual_checkpoint_installation_and_file_noninterference(self):
        module, reference = self.fixture()
        state = {"module." + name: value.float() for name, value in module.state_dict().items()}
        reference = state_references(state, torch)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "component.pt"
            torch.save(state, path)
            pin = file_pin(path, root)
            with patch("analysis.stage1_baseline_checkpoint_metadata.REMOTE", Path(root)):
                record = install_cpu_component(module, pin, reference, torch)
            self.assertEqual(record["matched_entries"], 2)
            self.assertEqual(file_pin(path, root), pin)

    def test_foreign_loader_hook_rejects_before_file_or_hook_access(self):
        module, reference = self.fixture()
        called = []
        hook = module._register_load_state_dict_pre_hook(lambda *args: called.append(True))
        with self.assertRaisesRegex(ValueError, "hook-free"):
            install_cpu_component(module, {}, reference, torch)
        self.assertFalse(called)
        self.assertTrue(module._load_state_dict_pre_hooks)
        hook.remove()


if __name__ == "__main__":
    unittest.main()
