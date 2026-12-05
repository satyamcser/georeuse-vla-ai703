import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch
from analysis.stage1_decoder_control_report import (
    check_boundary_association,
    exact_pair,
    query_controls,
    verified_tensors,
)
from analysis.stage1_joint_capture_report import private_path


def evidence(query):
    dense = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4).to(torch.bfloat16)
    positions = torch.arange(6) if query == 0 else torch.tensor([0, 2, 4, 5])
    actual = {
        "dense_inputs": dense,
        "dense_attention_mask": torch.ones(1, 6, dtype=torch.int64),
        "boundary_inputs": dense[:, positions].clone(),
        "boundary_output": dense[:, positions].clone(),
        "cache_position": positions,
        "position_ids": positions.unsqueeze(0),
    }
    replay = {}
    for layer in range(3):
        replay[f"full_positions_{layer}"] = torch.arange(6)
        for kind in ("key", "value"):
            value = dense.unsqueeze(1).clone() + layer
            actual[f"after_{kind}_{layer}"] = value
            actual[f"before_{kind}_{layer}"] = value.clone()
            replay[f"full_{kind}_{layer}"] = value.clone()
            if query:
                replay[f"conditioned_{kind}_{layer}"] = value.clone()
    replay["full_hidden_2"] = dense.clone()
    if query:
        replay["conditioned_positions"] = positions.clone()
        replay["conditioned_hidden"] = actual["boundary_output"].clone()
    return actual, replay


class DecoderControlTests(unittest.TestCase):
    def test_initial_exact_controls(self):
        actual, replay = evidence(0)
        result = query_controls(0, actual, replay, before_layers=2)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checks"]), 11)
        self.assertFalse(result["initial_conditioned_reference_available"])

    def test_cached_sparse_controls(self):
        actual, replay = evidence(1)
        result = query_controls(1, actual, replay, before_layers=3)
        self.assertTrue(result["passed"])
        self.assertEqual(result["forwarded_positions"], 4)

    def test_small_bf16_error_fails_without_tolerance(self):
        actual, replay = evidence(1)
        replay["conditioned_hidden"][0, 0, 0] = 0.001
        result = query_controls(1, actual, replay, before_layers=3)
        self.assertFalse(result["passed"])
        failed = [c for c in result["checks"] if not c["exact"]]
        self.assertEqual(failed[0]["different_elements"], 1)

    def test_kv_failure_is_retained(self):
        actual, replay = evidence(0)
        replay["full_key_1"][0, 0, 0, 0] += 1
        self.assertFalse(query_controls(0, actual, replay, before_layers=2)["passed"])

    def test_cached_unpruned_prefix_control_failure(self):
        actual, replay = evidence(1)
        replay["full_key_0"][0, 0, 0, 0] += 1
        self.assertFalse(query_controls(1, actual, replay, before_layers=3)["passed"])

    def test_dtype_mismatch_is_failure(self):
        self.assertFalse(exact_pair(torch.ones(2), torch.ones(2).double(), "dtype")["exact"])

    def test_shape_mismatch_is_failure(self):
        self.assertFalse(exact_pair(torch.ones(2), torch.ones(1, 2), "shape")["exact"])

    def test_invalid_positions_fail(self):
        for positions in (
            torch.tensor([0, 2, 2, 5]),
            torch.tensor([0, 4, 2, 5]),
            torch.tensor([0, 2, 4, 6]),
            torch.tensor([-1, 2, 4, 5]),
        ):
            with self.subTest(positions=positions):
                actual, replay = evidence(1)
                actual["cache_position"] = positions
                actual["position_ids"] = positions.unsqueeze(0)
                with self.assertRaises(ValueError):
                    query_controls(1, actual, replay, before_layers=3)

    def test_mask_fail_closed(self):
        actual, replay = evidence(1)
        actual["dense_attention_mask"][0, 1] = 0
        with self.assertRaises(ValueError):
            query_controls(1, actual, replay, before_layers=3)

    def test_initial_conditioned_reference_rejected(self):
        actual, replay = evidence(0)
        replay["conditioned_positions"] = torch.arange(6)
        with self.assertRaises(ValueError):
            query_controls(0, actual, replay, before_layers=2)

    def test_missing_old_cache_rejected(self):
        actual, replay = evidence(1)
        with self.assertRaises(ValueError):
            query_controls(1, actual, replay, before_layers=2)

    def test_input_values_unchanged(self):
        actual, replay = evidence(1)
        copies = {k: v.clone() for k, v in actual.items()}
        query_controls(1, actual, replay, before_layers=3)
        self.assertTrue(all(torch.equal(v, copies[k]) for k, v in actual.items()))

    def test_tensor_hash_layout_and_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for value in (torch.ones(2), torch.tensor([float("nan"), 1.0])):
                torch.save({"a": value}, root / "values.pt")
                row = {
                    "tensor_file": "values.pt",
                    "tensor_sha256": hashlib.sha256((root / "values.pt").read_bytes()).hexdigest(),
                    "tensor_layouts": {"a": {"shape": [2], "dtype": "torch.float32"}},
                }
                if torch.isfinite(value).all():
                    self.assertTrue(torch.equal(verified_tensors(root, row)["a"], value))
                    row["tensor_sha256"] = "0" * 64
                    with self.assertRaises(ValueError):
                        verified_tensors(root, row)
                    row["tensor_sha256"] = hashlib.sha256(
                        (root / "values.pt").read_bytes()
                    ).hexdigest()
                    row["tensor_layouts"]["a"]["shape"] = [1, 2]
                with self.assertRaises(ValueError):
                    verified_tensors(root, row)

    def test_outside_evidence_path_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("../escape.pt", "/tmp/escape.pt"):
                with self.assertRaises(ValueError):
                    private_path(Path(directory), name)

    def test_prefix_provenance_and_common_evidence_fields(self):
        evidence = {"current_images": ["primary", "wrist"], "frame_references": [0, 1]}
        capture = {
            "evidence": {**evidence, "envelope_association_known": True},
            "after_provenance": [[0], [1], [2]],
        }
        commit = {"slots": [[0], [1], [2]]}
        boundary = {"evidence": copy.deepcopy(evidence)}
        slot = {**copy.deepcopy(evidence), "slots": [[0], [1], [2], [3]]}
        check_boundary_association(capture, commit, boundary, slot)
        for name in ("current_images", "frame_references"):
            with self.subTest(name=name):
                changed = copy.deepcopy(boundary)
                changed["evidence"][name].reverse()
                with self.assertRaises(ValueError):
                    check_boundary_association(capture, commit, changed, slot)
        changed = copy.deepcopy(slot)
        changed["slots"][2][0] = 7
        with self.assertRaises(ValueError):
            check_boundary_association(capture, commit, boundary, changed)
        capture["evidence"]["envelope_association_known"] = False
        with self.assertRaises(ValueError):
            check_boundary_association(capture, commit, boundary, slot)


if __name__ == "__main__":
    unittest.main()
