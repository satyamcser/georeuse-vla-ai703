import random
import unittest
from types import SimpleNamespace

from test_baseline_prismatic_runtime import fixture as runtime_fixture
from test_baseline_prismatic_runtime import source_reference
from test_baseline_private_entry import fixture as private_fixture

from baselines.vla_cache import run_libero_private_baseline as private
from georeuse.experiments.baseline_prismatic_runtime import capture_prismatic_runtime


def connection(f, cache):
    values, cfg, roles, contract = runtime_fixture()
    cfg.use_vla_cache = cache
    contract["fields"]["cfg"]["use_vla_cache"] = cache
    cfg.__dict__.update(f.config)
    cfg.pretrained_checkpoint = f.checkpoint
    pins = source_reference(values, cfg, contract)
    witness = capture_prismatic_runtime(contract, pins, enabled=True)
    original = f.f.upstream.initialize_model

    def initialize_model(cfg):
        original(cfg)
        return values

    f.f.upstream.initialize_model = initialize_model
    expected = {**f.config, **contract["fields"]["cfg"]}
    controller = private.PrivateSetup(
        f.f.upstream,
        f.prepared,
        f.model_sources,
        f.endpoints,
        f.requirements,
        witness.read,
        private.private_source_pins(f.f.upstream, f.endpoints, witness.read),
        pins,
        expected,
        f.f.root,
    )
    return SimpleNamespace(
        controller=controller,
        witness=witness,
        cfg=cfg,
        values=values,
        roles=roles,
        pins=pins,
        original=initialize_model,
    )


class PrismaticPrivateConnectionTests(unittest.TestCase):
    def test_full_and_cache_bound_reader_connection_preserves_objects_and_rng(self):
        for cache in (False, True):
            with self.subTest(cache=cache), private_fixture(cache) as f:
                c = connection(f, cache)
                before, cfg_before = random.getstate(), dict(c.cfg.__dict__)
                try:
                    self.assertIs(f.f.upstream.initialize_model(c.cfg), c.values)
                    self.assertEqual(c.controller.sources(), c.pins)
                    self.assertEqual(c.controller.sources(), c.pins)
                    self.assertEqual(random.getstate(), before)
                    self.assertEqual(c.cfg.__dict__, cfg_before)
                    self.assertEqual(f.counts["init"], 1)
                    self.assertEqual(f.counts["load"], 1)
                    self.assertEqual(f.f.counters["actions"], 0)
                    self.assertTrue(c.witness.summary()["required_python_roles_bound"])
                    self.assertFalse(c.witness.summary()["gpu_launch_authorized"])
                    self.assertFalse(c.witness.summary()["checkpoint_consumption_verified"])
                finally:
                    c.controller.close()
                    c.witness.close()
                self.assertIs(f.f.upstream.initialize_model, c.original)
                self.assertIs(f.loader.load_file, f.original_loader)
                self.assertTrue(c.controller.closed)
                self.assertTrue(c.witness.closed)
                self.assertIsNone(c.witness._identities)

    def test_required_field_mismatch_blocks_before_queries_without_repair(self):
        with private_fixture() as f:
            c = connection(f, False)
            try:
                f.f.upstream.initialize_model(c.cfg)
                c.roles["proprio"].proprio_dim = 7
                with self.assertRaisesRegex(ValueError, "field values differ: proprio"):
                    c.controller.sources()
                self.assertEqual(c.roles["proprio"].proprio_dim, 7)
                self.assertEqual(f.f.counters["actions"], 0)
                self.assertFalse(c.controller.valid)
                self.assertFalse(c.witness.valid)
            finally:
                c.controller.close()
                c.witness.close()
            self.assertIs(f.loader.load_file, f.original_loader)

    def test_backend_identity_replacement_latches_failure_and_preserves_foreign(self):
        with private_fixture() as f:
            c = connection(f, False)
            try:
                f.f.upstream.initialize_model(c.cfg)
                c.controller.sources()
                foreign = object()
                c.roles["tokenizer"]._tokenizer = foreign
                with self.assertRaisesRegex(ValueError, "identity changed"):
                    c.controller.sources()
                self.assertIs(c.roles["tokenizer"]._tokenizer, foreign)
                self.assertEqual(f.f.counters["actions"], 0)
                self.assertFalse(c.controller.valid)
                self.assertFalse(c.witness.valid)
            finally:
                c.controller.close()
                c.witness.close()
            self.assertIs(f.f.upstream.initialize_model, c.original)

    def test_original_initialization_error_identity_and_owned_cleanup(self):
        error = RuntimeError("FAKE original private setup failure")
        with private_fixture(init_error=error) as f:
            c = connection(f, False)
            try:
                with self.assertRaises(RuntimeError) as caught:
                    f.f.upstream.initialize_model(c.cfg)
                self.assertIs(caught.exception, error)
                self.assertEqual(f.f.counters["actions"], 0)
                self.assertEqual(f.counts["load"], 0)
            finally:
                c.controller.close()
                c.witness.close()
            self.assertIs(f.f.upstream.initialize_model, c.original)
            self.assertIs(f.loader.load_file, f.original_loader)


if __name__ == "__main__":
    unittest.main()
