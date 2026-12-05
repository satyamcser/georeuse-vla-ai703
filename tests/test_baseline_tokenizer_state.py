import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from analysis import stage1_baseline_tokenizer_state_probe as probe
from georeuse.experiments.baseline_native_bindings import native_binding_manifest
from georeuse.experiments.baseline_tokenizer_state import (
    SECTIONS,
    capture_tokenizer_state,
    state_digest,
)

try:
    import tokenizers
except ImportError:
    tokenizers = None


def reference():
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {"<unk>": 0, "a": 1},
            "merges": [],
        },
    }


class TokenizerJsonTests(unittest.TestCase):
    def test_default_off_does_not_touch_inputs(self):
        self.assertIsNone(capture_tokenizer_state(object(), enabled=False))
        self.assertIsNone(capture_tokenizer_state(object(), enabled=None))
        with self.assertRaises(ValueError):
            capture_tokenizer_state(enabled=1)

    def test_canonical_order_not_whitespace_and_reference_unchanged(self):
        value = reference()
        saved = copy.deepcopy(value)
        self.assertEqual(
            state_digest(json.dumps(value)), state_digest(json.dumps(value, sort_keys=True))
        )
        self.assertEqual(value, saved)

    def test_sections_duplicates_nonfinite_and_budget_reject(self):
        for name in SECTIONS:
            value = reference()
            value.pop(name)
            with self.subTest(section=name), self.assertRaises(ValueError):
                state_digest(json.dumps(value))
        for raw in ('{"x":1,"x":2}', '{"x":NaN}', "[0]", None):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                state_digest(raw)
        with patch("georeuse.experiments.baseline_tokenizer_state.MAX_STATE_BYTES", 1):
            with self.assertRaises(ValueError):
                state_digest(json.dumps(reference()))

    def test_nonbaseline_padding_truncation_and_model_reject(self):
        for key, value in (("padding", {}), ("truncation", {}), ("model", {"type": "WordPiece"})):
            state = reference()
            state[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                state_digest(json.dumps(state))

    def test_probe_rejects_local_root_before_imports(self):
        with patch.object(probe, "ROOT", Path("/home/satyam/Documents/AI.703")):
            with self.assertRaisesRegex(ValueError, "original remote"):
                probe.probe("0" * 64)

    def test_probe_rejects_missing_cache_before_input_read(self):
        with (
            patch.object(probe, "ROOT", probe.REMOTE / "repo"),
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}, clear=True),
            self.assertRaisesRegex(ValueError, "BEFORE imports"),
        ):
            probe.probe("0" * 64)

    def test_probe_rejects_changed_manifest_before_imports(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "artifacts"
        ) as tmp:
            remote = Path(tmp)
            root = remote / "repo"
            (root / "analysis").mkdir(parents=True)
            manifest = root / "analysis/stage1_full_policy_tokenizer_sources_20261011.json"
            manifest.write_text("{}")
            env = {
                key: str(remote / "cache")
                for key in (
                    "TMPDIR",
                    "PYTHONPYCACHEPREFIX",
                    "XDG_CACHE_HOME",
                    "XDG_CONFIG_HOME",
                    "HF_HOME",
                    "HF_HUB_CACHE",
                    "TRANSFORMERS_CACHE",
                    "MPLCONFIGDIR",
                    "TORCH_HOME",
                    "LIBERO_CONFIG_PATH",
                )
            }
            env["CUDA_VISIBLE_DEVICES"] = ""
            with (
                patch.object(probe, "ROOT", root),
                patch.object(probe, "REMOTE", remote),
                patch.dict("os.environ", env, clear=True),
                self.assertRaisesRegex(ValueError, "manifest changed"),
            ):
                probe.probe("0" * 64)


@unittest.skipIf(tokenizers is None, "Original remote native tokenizer controls required")
class NativeTokenizerTests(unittest.TestCase):
    def fixture(self):
        # This is an independent tiny declaration, not a snapshot of observed native state.
        raw = json.dumps(reference())
        backend = tokenizers.Tokenizer.from_str(raw)
        native = sys.modules["tokenizers.tokenizers"]
        bindings = {"tokenizer": (tokenizers, "Tokenizer", native, ("Tokenizer",))}
        expected = native_binding_manifest(bindings)
        witness = capture_tokenizer_state(bindings, expected, raw, enabled=True)
        return SimpleNamespace(_tokenizer=backend), witness

    def test_real_native_serialization_no_encoding_rng_state_unchanged(self):
        tokenizer, witness = self.fixture()
        before = tokenizer._tokenizer.to_str()
        rng = random.getstate()
        pins = witness.read(tokenizer)
        self.assertTrue(pins)
        self.assertEqual(pins, witness.read(tokenizer))
        self.assertEqual(before, tokenizer._tokenizer.to_str())
        self.assertEqual(rng, random.getstate())
        self.assertTrue(witness.summary()["tokenizer_state_verified"])
        self.assertFalse(witness.summary()["gpu_launch_authorized"])
        witness.close()
        self.assertTrue(witness.summary()["closed"])

    def test_changed_native_state_fails_without_repair_or_encoding(self):
        tokenizer, witness = self.fixture()
        tokenizer._tokenizer.add_tokens(["foreign"])
        before = tokenizer._tokenizer.to_str()
        with self.assertRaises(ValueError):
            witness.read(tokenizer)
        self.assertEqual(before, tokenizer._tokenizer.to_str())
        self.assertFalse(witness.summary()["valid"])
        witness.close()

    def test_backend_carrier_identity_closed_and_latched_failure(self):
        tokenizer, witness = self.fixture()
        witness.read(tokenizer)
        foreign = SimpleNamespace(_tokenizer=tokenizer._tokenizer)
        with self.assertRaises(ValueError):
            witness.read(foreign)
        with self.assertRaises(ValueError):
            witness.read(tokenizer)
        witness.close()
        with self.assertRaises(ValueError):
            witness.read(tokenizer)

    def test_native_reference_mismatch_rejects_before_serialization(self):
        native = sys.modules.get("tokenizers.tokenizers")
        bindings = {"tokenizer": (tokenizers, "Tokenizer", native, ("Tokenizer",))}
        expected = native_binding_manifest(bindings)
        expected["scope"] = "foreign"
        with self.assertRaises(ValueError):
            capture_tokenizer_state(bindings, expected, json.dumps(reference()), enabled=True)


if __name__ == "__main__":
    unittest.main()
