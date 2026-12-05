import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

try:
    from safetensors import safe_open
    from safetensors.torch import save_file
except ModuleNotFoundError:
    safe_open = save_file = None

from analysis.stage1_baseline_input_audit import file_pin
from analysis.stage1_baseline_model_references import shard_references
from georeuse.experiments.baseline_installed_weights import compare_registered


@unittest.skipIf(safe_open is None, "Native safetensors unavailable in this local runtime")
class ModelReferenceTests(unittest.TestCase):
    def fixture(self, root):
        module = torch.nn.Linear(2, 1).to(dtype=torch.bfloat16).eval()
        path = Path(root) / "model.safetensors"
        save_file(dict(module.state_dict()), str(path))
        metadata = {
            name: {"shape": list(value.shape), "dtype": "BF16"}
            for name, value in module.state_dict().items()
        }
        return module, file_pin(path, root), metadata

    def test_actual_safe_open_references_bind_actual_cpu_installed_state(self):
        with tempfile.TemporaryDirectory() as root:
            module, pin, metadata = self.fixture(root)
            with patch("analysis.stage1_baseline_checkpoint_metadata.REMOTE", Path(root)):
                rows = shard_references(pin, metadata, safe_open, torch)
            result = compare_registered(module, {"tensors": rows}, torch, "cpu")
            self.assertEqual(result["matched_entries"], 2)
            self.assertEqual(file_pin(pin["path"], root), pin)

    def test_full_shard_content_change_rejects_before_native_reader(self):
        with tempfile.TemporaryDirectory() as root:
            _, pin, metadata = self.fixture(root)
            pin["sha256"] = "0" * 64
            with patch("analysis.stage1_baseline_checkpoint_metadata.REMOTE", Path(root)):
                with self.assertRaisesRegex(ValueError, "full shard hash"):
                    shard_references(pin, metadata, lambda *args, **kw: self.fail("No read"), torch)

    def test_name_shape_dtype_metadata_reject(self):
        with tempfile.TemporaryDirectory() as root:
            _, pin, metadata = self.fixture(root)
            for change in ("key", "shape", "dtype"):
                altered = copy.deepcopy(metadata)
                if change == "key":
                    altered.pop("bias")
                elif change == "shape":
                    altered["bias"]["shape"] = [2]
                else:
                    altered["bias"]["dtype"] = "F32"
                with self.subTest(change=change):
                    with patch("analysis.stage1_baseline_checkpoint_metadata.REMOTE", Path(root)):
                        with self.assertRaises(ValueError):
                            shard_references(pin, altered, safe_open, torch)

    def test_file_mutation_after_tensor_read_rejects(self):
        with tempfile.TemporaryDirectory() as root:
            _, pin, metadata = self.fixture(root)

            class Mutating:
                def __enter__(self):
                    self.handle = safe_open(pin["path"], framework="pt", device="cpu")
                    return self.handle.__enter__()

                def __exit__(self, *args):
                    result = self.handle.__exit__(*args)
                    with Path(pin["path"]).open("ab") as sink:
                        sink.write(b"changed")
                    return result

            with patch("analysis.stage1_baseline_checkpoint_metadata.REMOTE", Path(root)):
                with self.assertRaisesRegex(ValueError, "changed during tensor reads"):
                    shard_references(pin, metadata, lambda *a, **kw: Mutating(), torch)


if __name__ == "__main__":
    unittest.main()
