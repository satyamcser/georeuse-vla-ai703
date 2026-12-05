import copy
import json
import unittest

from analysis.stage1_baseline_checkpoint_metadata import associations, unique_object


class CheckpointMetadataTests(unittest.TestCase):
    def fixture(self):
        index = {"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}
        shards = {
            "one.safetensors": {"a": {"shape": [2, 3], "dtype": "BF16"}},
            "two.safetensors": {"b": {"shape": [], "dtype": "F32"}},
        }
        return index, shards

    def test_complete_association_copies_metadata_and_preserves_inputs(self):
        index, shards = self.fixture()
        before = copy.deepcopy((index, shards))
        result = associations(index, shards)
        self.assertEqual(
            result["a"], {"shard": "one.safetensors", "shape": [2, 3], "dtype": "BF16"}
        )
        result["a"]["shape"].append(9)
        self.assertEqual((index, shards), before)

    def test_missing_extra_duplicate_and_wrong_shard_reject(self):
        for mode in ("missing", "extra", "duplicate", "wrong", "empty"):
            index, shards = self.fixture()
            if mode == "missing":
                shards.pop("two.safetensors")
            elif mode == "extra":
                shards["extra.safetensors"] = {"z": {"shape": [], "dtype": "F32"}}
            elif mode == "duplicate":
                shards["two.safetensors"]["a"] = shards["one.safetensors"]["a"]
            elif mode == "wrong":
                index["weight_map"]["a"] = "two.safetensors"
            else:
                shards["one.safetensors"].clear()
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                associations(index, shards)

    def test_missing_indexed_tensor_rejects(self):
        index, shards = self.fixture()
        index["weight_map"]["c"] = "two.safetensors"
        with self.assertRaisesRegex(ValueError, "Missing indexed"):
            associations(index, shards)

    def test_path_escape_and_unsupported_names_reject(self):
        for name in ("../one.safetensors", "/one.safetensors", "one.bin", None):
            index, shards = self.fixture()
            index["weight_map"]["a"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                associations(index, shards)

    def test_shape_type_rank_and_dtype_reject(self):
        for shape, dtype in (
            ([True], "F32"),
            ([-1], "F32"),
            ([1] * 17, "F32"),
            ([1], object()),
            ((1,), "F32"),
        ):
            index, shards = self.fixture()
            shards["one.safetensors"]["a"] = {"shape": shape, "dtype": dtype}
            with self.assertRaises(ValueError):
                associations(index, shards)

    def test_duplicate_json_keys_and_empty_denominator_reject(self):
        with self.assertRaises(ValueError):
            json.loads('{"weight_map":{},"weight_map":{}}', object_pairs_hook=unique_object)
        with self.assertRaises(ValueError):
            associations({"weight_map": {}}, {})


if __name__ == "__main__":
    unittest.main()
