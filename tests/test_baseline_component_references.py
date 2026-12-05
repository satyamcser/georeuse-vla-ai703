import hashlib
import io
import random
import tempfile
import unittest
import zipfile
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import torch

from analysis.stage1_baseline_component_references import (
    MAX_BYTES,
    archive_contract,
    component_reference,
    state_references,
    tensor_sha,
)
from analysis.stage1_baseline_input_audit import file_pin


class ComponentReferenceTests(unittest.TestCase):
    def test_raw_cast_hashes_ddp_mapping_and_noninterference(self):
        tensor = torch.tensor([1.234567, -2.5, float("nan")], dtype=torch.float32)
        before, version = tensor.clone(), tensor._version
        rng, py_rng = torch.get_rng_state().clone(), random.getstate()
        rows = state_references(OrderedDict([("module.layer.weight", tensor)]), torch)
        row = rows["tensors"]["layer.weight"]
        self.assertEqual(row["raw_name"], "module.layer.weight")
        self.assertEqual(row["shape"], [3])
        self.assertEqual(row["nonfinite_elements"], 1)
        self.assertEqual(
            row["raw_contiguous_bytes_sha256"], hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        )
        cast = tensor.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
        self.assertEqual(
            row["declared_cpu_bfloat16_bytes_sha256"], hashlib.sha256(cast).hexdigest()
        )
        self.assertTrue(torch.allclose(tensor, before, equal_nan=True))
        self.assertEqual(tensor._version, version)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(py_rng, random.getstate())

    def test_scalars_empty_and_existing_bfloat16_hashes(self):
        for tensor in (
            torch.tensor(2.0),
            torch.empty(0),
            torch.tensor([1.0], dtype=torch.bfloat16),
        ):
            with self.subTest(shape=tensor.shape):
                raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
                self.assertEqual(tensor_sha(tensor, torch), hashlib.sha256(raw).hexdigest())

    def test_dictionary_names_and_ddp_collisions_reject(self):
        tensor = torch.ones(1)
        for state in (
            {},
            [],
            {True: tensor},
            {"module.": tensor},
            {"x": tensor, "module.x": tensor},
        ):
            with self.subTest(state=type(state)), self.assertRaises(ValueError):
                state_references(state, torch)

    def test_unsupported_tensor_types_layouts_dtypes_reject(self):
        for tensor in (
            object(),
            torch.ones(2, 3).t(),
            torch.ones(2, dtype=torch.int64),
            torch.ones(1, device="meta"),
        ):
            with self.subTest(kind=type(tensor)), self.assertRaises(ValueError):
                tensor_sha(tensor, torch)

    def make_archive(self, members, compression=zipfile.ZIP_STORED):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=compression) as archive:
            for name in members:
                archive.writestr("archive/" + name, b"0")
        buffer.seek(0)
        return buffer

    def test_torchscript_traversal_and_compressed_archives_reject(self):
        for extra in ("constants.pkl", "code/model.py", "../data/0", "data/not_number"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                archive_contract(self.make_archive(["data.pkl", "version", extra]))
        with self.assertRaises(ValueError):
            archive_contract(self.make_archive(["data.pkl", "version"], zipfile.ZIP_DEFLATED))

    def test_archive_missing_metadata_and_expanded_budget_reject(self):
        with self.assertRaises(ValueError):
            archive_contract(self.make_archive(["data/0"]))
        with patch("analysis.stage1_baseline_component_references.MAX_BYTES", 2):
            with self.assertRaisesRegex(ValueError, "Expanded checkpoint"):
                archive_contract(self.make_archive(["data.pkl", "version", "data/0"]))

    def test_actual_small_checkpoint_roundtrip_and_rng(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "weights.pt"
            torch.save({"module.x": torch.tensor([1.0, 2.0])}, path)
            pin = file_pin(path, root)
            result = component_reference(pin, root, torch)
            self.assertEqual(result["tensor_count"], 1)
            self.assertTrue(result["rng_unchanged"])
            self.assertFalse(result["archive"]["torchscript"])
            self.assertEqual(file_pin(path, root), pin)

    def test_bad_hash_size_symlink_and_escape_never_reach_loader(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "weights.pt"
            torch.save({"x": torch.ones(1)}, path)
            pin = file_pin(path, root)
            link = Path(root) / "alias.pt"
            link.symlink_to(path)
            cases = [
                dict(pin, sha256="0" * 64),
                dict(pin, bytes=1),
                dict(pin, bytes=MAX_BYTES + 1),
                dict(pin, path=str(link)),
                dict(pin, path="/outside/weights.pt"),
            ]
            with patch.object(torch, "load", side_effect=AssertionError("Loader must not run")):
                for changed in cases:
                    with self.subTest(changed=changed), self.assertRaises(ValueError):
                        component_reference(changed, root, torch)

    def test_postload_checkpoint_mutation_rejects(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "weights.pt"
            torch.save({"x": torch.ones(1)}, path)
            pin = file_pin(path, root)
            original = torch.load

            def mutate(source, **kwargs):
                result = original(source, **kwargs)
                with path.open("ab") as sink:
                    sink.write(b"changed")
                return result

            with (
                patch.object(torch, "load", side_effect=mutate),
                self.assertRaisesRegex(ValueError, "changed during"),
            ):
                component_reference(pin, root, torch)


if __name__ == "__main__":
    unittest.main()
