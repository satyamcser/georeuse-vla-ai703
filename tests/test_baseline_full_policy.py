import contextlib
import copy
import json
import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from test_baseline_installed_weights import fixture as weight_fixture
from test_baseline_private_entry import fixture as private_fixture
from test_baseline_tokenizer_state import reference

from baselines.vla_cache import run_libero_private_baseline as private
from georeuse.experiments import baseline_full_policy as policy
from georeuse.experiments import baseline_prismatic_runtime as runtime
from georeuse.experiments import baseline_tokenizer_state as tokenizer
from georeuse.experiments.baseline_native_bindings import native_binding_manifest
from georeuse.experiments.baseline_runtime_capture import (
    callable_source_pins,
    initialized_component_sources,
)

try:
    import tokenizers
except ImportError:
    tokenizers = None


class WiringRuntime:
    """Wiring fixture only: deliberately NOT the actual Prismatic backend."""

    def __init__(self, contract, sources):
        self.sources = sources
        self.closed, self.reads = False, 0
        self.effect = None

    def read(self, values, cfg):
        self.reads += 1
        if self.effect is not None:
            self.effect(values, cfg)
        return dict(self.sources)

    def summary(self):
        return {"fake_wiring_only": True, "reads": self.reads, "closed": self.closed}

    def close(self):
        self.closed = True


class WiringProcessor:
    def __init__(self, carrier):
        self.tokenizer = carrier


@contextlib.contextmanager
def fixture():
    modules, refs = zip(*(weight_fixture() for _ in range(3)), strict=True)
    carrier = SimpleNamespace(_tokenizer=tokenizers.Tokenizer.from_str(json.dumps(reference())))
    values = (*modules, None, WiringProcessor(carrier))
    cfg = SimpleNamespace(seed=7, use_vla_cache=False)
    tokenizer_bindings = {
        "tokenizer": (tokenizers, "Tokenizer", sys.modules["tokenizers.tokenizers"], ("Tokenizer",))
    }
    # Discovery here is an explicit tiny CPU fixture, never real launch authority.
    backend_bindings = policy.backend_bindings(torch)
    backend_reference = native_binding_manifest(backend_bindings)
    native_reference = native_binding_manifest(tokenizer_bindings)
    backend_flags = {name: torch._C.__dict__[name]() for name in policy.BACKEND_GETTERS}
    root_sources = initialized_component_sources(values)["source_pins"]
    with patch.object(runtime, "PrismaticRuntimeWitness", WiringRuntime):
        sources = policy._merge(
            root_sources,
            callable_source_pins(
                policy.weights.InstalledWeightReader, policy.weights.compare_registered
            ),
            callable_source_pins(
                tokenizer.TokenizerStateWitness, tokenizer.state_digest, tokenizer.strict_json
            ),
            native_reference["source_pins"],
            backend_reference["source_pins"],
            callable_source_pins(*policy._observer_functions(torch)),
        )
        options = {
            "contract": {"fake_wiring_only": True},
            "runtime_sources": root_sources,
            "weight_references": dict(zip(("model", "head", "proprio"), refs, strict=True)),
            "tokenizer_bindings": tokenizer_bindings,
            "tokenizer_native_reference": native_reference,
            "tokenizer_state_reference": json.dumps(reference()),
            "backend_native_reference": backend_reference,
            "backend_flags": backend_flags,
            "expected_sources": sources,
            "torch": torch,
            "numpy": np,
            "device": "cpu",
        }
        witness = policy.FullPolicyReader(**options)
        try:
            yield SimpleNamespace(values=values, cfg=cfg, witness=witness, options=options)
        finally:
            witness.close()


class FullPolicyGuardsTests(unittest.TestCase):
    def test_default_off_no_inspection_or_heavy_import(self):
        self.assertIsNone(policy.full_policy_reader(enabled=False, torch=object()))
        self.assertIsNone(policy.full_policy_reader(enabled=None, torch=object()))
        with self.assertRaises(ValueError):
            policy.full_policy_reader(enabled=1)

    def test_all_backend_flags_required_before_any_witness(self):
        options = dict(
            contract=None,
            runtime_sources=None,
            weight_references=None,
            tokenizer_bindings=None,
            tokenizer_native_reference=None,
            tokenizer_state_reference=None,
            backend_native_reference=None,
            expected_sources=None,
            torch=None,
            numpy=None,
            device="cpu",
        )
        for flags in ({}, dict.fromkeys(policy.BACKEND_GETTERS, 1), {"missing": False}):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "boolean flags"):
                policy.FullPolicyReader(backend_flags=flags, **options)

    def test_conflicting_source_union_rejects(self):
        with self.assertRaises(ValueError):
            policy._merge({"a": "1"}, {"a": "2"})
        with self.assertRaises(ValueError):
            policy._merge({})


@unittest.skipIf(tokenizers is None, "Original remote Tokenizers composition controls required")
class FullPolicyWiringTests(unittest.TestCase):
    def test_all_components_sources_cpu_state_and_repeated_reads(self):
        with fixture() as f:
            reference_before = copy.deepcopy(f.options["weight_references"])
            rng, cpu_rng = random.getstate(), torch.get_rng_state().clone()
            versions = [p._version for m in f.values[:3] for p in m.parameters()]
            self.assertEqual(f.witness.read(f.values, f.cfg), f.options["expected_sources"])
            self.assertEqual(f.witness.read(f.values, f.cfg), f.options["expected_sources"])
            self.assertEqual(random.getstate(), rng)
            self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
            self.assertEqual(versions, [p._version for m in f.values[:3] for p in m.parameters()])
            self.assertEqual(reference_before, f.options["weight_references"])
            result = f.witness.summary()
            self.assertEqual(result["reads"], 2)
            for name in (
                "gpu_launch_authorized",
                "live_backend_validated",
                "stage1_exit_certified",
                "checkpoint_consumption_verified",
            ):
                self.assertFalse(result[name])

    def test_component_error_identity_and_failure_latch(self):
        with fixture() as f:
            error = RuntimeError("Original component error")

            def fail(*args):
                raise error

            f.witness._runtime.effect = fail
            with self.assertRaises(RuntimeError) as caught:
                f.witness.read(f.values, f.cfg)
            self.assertIs(caught.exception, error)
            self.assertFalse(f.witness.valid)
            with self.assertRaises(ValueError):
                f.witness.read(f.values, f.cfg)

    def test_changed_weights_tokenizer_flags_source_and_roots_reject(self):
        for change in ("weights", "tokenizer", "flags", "source", "roots"):
            with self.subTest(change=change), fixture() as f:
                restore = None
                values = f.values
                if change == "weights":
                    with torch.no_grad():
                        f.values[0][0].weight.add_(1)
                elif change == "tokenizer":
                    f.values[4].tokenizer._tokenizer.add_tokens(["foreign"])
                elif change == "flags":
                    previous = torch._C._get_math_sdp_enabled()
                    torch._C._set_sdp_use_math(not previous)

                    def restore(_previous=previous):
                        torch._C._set_sdp_use_math(_previous)
                elif change == "source":
                    f.witness._expected = {"incomplete": "0" * 64}
                else:
                    f.witness.read(values, f.cfg)
                    values = (*values[:4], WiringProcessor(values[4].tokenizer))
                try:
                    with self.assertRaises(ValueError):
                        f.witness.read(values, f.cfg)
                    self.assertFalse(f.witness.valid)
                finally:
                    if restore is not None:
                        restore()

    def test_global_rebinding_rejects_without_calling_foreign_reader(self):
        with fixture() as f:
            called = []
            with patch.object(policy.weights, "bfloat16_digest", lambda *args: called.append(True)):
                with self.assertRaises(ValueError):
                    f.witness.read(f.values, f.cfg)
            self.assertFalse(called)
            self.assertFalse(f.witness.valid)

    def test_rng_config_and_tensor_version_mutation_reject_without_repair(self):
        for change in ("rng", "config", "tensor"):
            with self.subTest(change=change), fixture() as f:

                def effect(values, cfg, _change=change):
                    if _change == "rng":
                        random.random()
                    elif _change == "config":
                        cfg.seed += 1
                    else:
                        with torch.no_grad():
                            values[0][0].weight.copy_(values[0][0].weight)

                f.witness._runtime.effect = effect
                with self.assertRaisesRegex(ValueError, "changed"):
                    f.witness.read(f.values, f.cfg)
                self.assertFalse(f.witness.valid)

    def test_owned_close_and_constructor_failure_cleanup(self):
        with fixture() as f:
            owned = (
                f.witness._runtime,
                f.witness._tokenizer,
                f.witness._native,
                f.witness._weights,
            )
            f.witness.close()
            f.witness.close()
            self.assertTrue(all(w.closed for w in owned))
            self.assertIsNone(f.witness._roots)
            with self.assertRaises(ValueError):
                f.witness.read(f.values, f.cfg)
            changed = dict(f.options, tokenizer_state_reference="{}")
            with self.assertRaises(ValueError):
                policy.FullPolicyReader(**changed)

    def test_private_setup_both_modes_prequery_gate_original_tuple_and_owned_cleanup(self):
        for cache in (False, True):
            with self.subTest(cache=cache), private_fixture(cache) as p, fixture() as f:
                cfg = SimpleNamespace(**p.config, pretrained_checkpoint=p.checkpoint)

                def initialize_model(cfg):
                    p.init(cfg)
                    return f.values

                p.f.upstream.initialize_model = initialize_model
                controller = private.PrivateSetup(
                    p.f.upstream,
                    p.prepared,
                    p.model_sources,
                    p.endpoints,
                    p.requirements,
                    f.witness.read,
                    private.private_source_pins(p.f.upstream, p.endpoints, f.witness.read),
                    f.options["expected_sources"],
                    p.config,
                    p.f.root,
                )
                try:
                    self.assertIs(p.f.upstream.initialize_model(cfg), f.values)
                    self.assertEqual(controller.sources(), f.options["expected_sources"])
                    self.assertEqual(p.f.counters["actions"], 0)
                    self.assertEqual(p.counts["init"], 1)
                    self.assertEqual(p.counts["load"], 1)
                    self.assertTrue(controller.summary()["valid"])
                finally:
                    controller.close()
                self.assertIs(p.f.upstream.initialize_model, initialize_model)
                self.assertIs(p.loader.load_file, p.original_loader)


if __name__ == "__main__":
    unittest.main()
