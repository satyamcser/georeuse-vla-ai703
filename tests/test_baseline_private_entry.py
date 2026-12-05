import contextlib
import functools
import json
import random
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from test_baseline_checkpoint_layout import fixture as layout_fixture
from test_baseline_checkpoint_layout import run_fake_setup
from test_baseline_runtime_capture import FakeModel, FakeProcessor
from test_baseline_timing_entry import candidate_python_book, entry_fixture, georeuse_entry_fixture, runner

from baselines.vla_cache import run_libero_private_baseline as private
from baselines.vla_cache.matched_python_ownership import validate_python_ownership
from baselines.vla_cache.run_libero_baseline_timing import function_pins
from baselines.vla_cache.run_libero_matched_connection import run_matched_private_case
from georeuse.experiments.baseline_checkpoint_layout import materialize_checkpoint
from georeuse.experiments.baseline_query_timing import loaded_function_pins
from georeuse.experiments.baseline_runtime_capture import callable_source_pins


@contextlib.contextmanager
def fixture(
    cache=False, *, action_error=None, init_error=None, setup=True, load=True,
    georeuse=False, stable_action=False,
):
    values = (FakeModel(), None, None, None, FakeProcessor())
    with layout_fixture() as (_, plan, model_sources), contextlib.ExitStack() as stack:
        if georeuse:
            f, _ = stack.enter_context(georeuse_entry_fixture(candidate_model=values[0]))
            cache = True
        else:
            f = stack.enter_context(entry_fixture(cache, action_error=action_error))
        prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
        checkpoint = Path(plan["checkpoint"])
        f.args.pretrained_checkpoint = checkpoint
        original_init = f.upstream.initialize_model
        original_action = f.upstream.get_action
        loader = ModuleType("private_entry_fake_loader")
        sentinel = object()
        counts = {"init": 0, "load": 0, "reader": 0}
        checkpoints = []

        def load_file(path, *, unchanged=None):
            counts["load"] += 1
            checkpoints.append(path)
            if unchanged is not sentinel:
                raise AssertionError("Original kwargs changed")
            return sentinel

        loader.load_file = load_file

        def initialize_model(cfg):
            counts["init"] += 1
            if init_error is not None:
                raise init_error
            if setup:
                run_fake_setup(prepared, model_sources)
            if load:
                result = loader.load_file(checkpoint / "weights.safetensors", unchanged=sentinel)
                if result is not sentinel:
                    raise AssertionError("Original loader result changed")
            f.setup_counts["initialize"] += 1
            if georeuse or stable_action:
                return values

            @functools.wraps(original_action)
            def after_setup(*args, **kwargs):
                return original_action(*args, **kwargs)

            f.upstream.get_action = after_setup
            return values

        runtime_pins = callable_source_pins(FakeModel, FakeProcessor)

        def reader(actual, cfg):
            counts["reader"] += 1
            if actual is not values or Path(cfg.pretrained_checkpoint) != checkpoint:
                raise AssertionError("Wrong original objects/config associated")
            if "predict_action" in vars(actual[0]):
                raise AssertionError("Runtime reader must see the original predictor")
            return dict(runtime_pins)

        endpoints = {"fake-shard": (loader, "load_file", "path")}
        requirements = {"fake-shard": {str(checkpoint / "weights.safetensors"): (1, 1)}}
        config = {
            "model_family": "openvla",
            "use_wandb": False,
            "load_in_8bit": False,
            "load_in_4bit": False,
            "use_vla_cache": cache,
            "seed": 7,
            "task_suite_name": "libero_spatial",
            "num_trials_per_task": 2,
        }
        f.upstream.initialize_model = initialize_model
        entry = dict(f.options)
        entry.pop("enabled")
        entry.pop("loaded_runtime_sources")
        entry["expected_entry_sources"] = function_pins(
            runner.main, f.upstream.setup_logging, private.run_private_baseline_case
        )
        entry["expected_runtime_sources"] = runtime_pins
        if not georeuse:
            entry["expected_query_sources"] = {
                **loaded_function_pins(f.upstream),
                **({} if stable_action else callable_source_pins(initialize_model)),
            }
        entry["input_file_pins"] = {
            str(path): digest
            for path, digest in f.options["input_file_pins"].items()
            if not Path(path).is_relative_to(Path(f.parent / "checkpoint"))
        }
        entry["input_file_pins"].update(
            {pin["path"]: pin["sha256"] for pin in prepared["copied"].values()}
        )
        options = {
            "enabled": True,
            "prepared": prepared,
            "model_source_pins": model_sources,
            "loader_endpoints": endpoints,
            "loader_requirements": requirements,
            "runtime_reader": reader,
            "expected_init_config": config,
            "expected_setup_sources": private.private_source_pins(f.upstream, endpoints, reader),
            **entry,
        }
        try:
            yield SimpleNamespace(
                f=f,
                options=options,
                prepared=prepared,
                model_sources=model_sources,
                endpoints=endpoints,
                requirements=requirements,
                reader=reader,
                config=config,
                init=initialize_model,
                loader=loader,
                original_loader=load_file,
                counts=counts,
                values=values,
                checkpoint=checkpoint,
                checkpoints=checkpoints,
            )
        finally:
            f.upstream.initialize_model = original_init


def invoke(f):
    return private.run_private_baseline_case(runner, f.f.upstream, f.f.args, **f.options)


def status(f):
    return json.loads((f.f.root / "private-entry-status.json").read_text())


def controller(f):
    return private.PrivateSetup(
        f.f.upstream,
        f.prepared,
        f.model_sources,
        f.endpoints,
        f.requirements,
        f.reader,
        f.options["expected_setup_sources"],
        f.options["expected_runtime_sources"],
        f.config,
        f.f.root,
    )


def effect_reader(checkpoint, name, previous):
    def reader(values, cfg):
        (checkpoint / name).write_bytes(b"FAKE READER EFFECT")
        return previous(values, cfg)

    return reader


def consumption_fixture(f, *, matched_delta=0):
    installed = {
        role: {"matched_entries": 1, "bfloat16_bytes": 2, "device": "cuda:0"}
        for role in ("model", "head", "proprio")
    }
    reference = {
        "schema": "georeuse-checkpoint-consumption-reference-v1",
        "loader_counts": {
            role: {path: bounds[0] for path, bounds in paths.items()}
            for role, paths in f.requirements.items()
        },
        "installed_weights": installed,
    }

    def runtime_status():
        matched = {role: dict(row) for role, row in installed.items()}
        matched["model"]["matched_entries"] += matched_delta
        return {
            "valid": True,
            "closed": False,
            "reads": f.counts["reader"],
            "source_pins": dict(f.options["expected_runtime_sources"]),
            "components": {
                "runtime": {
                    "valid": True,
                    "closed": False,
                    "required_python_roles_bound": True,
                },
                "weights": {
                    "valid": True,
                    "closed": False,
                    "installed_weight_bytes_verified": True,
                    "matched": matched,
                },
                "tokenizer": {
                    "valid": True,
                    "closed": False,
                    "tokenizer_state_verified": True,
                },
                "native": {"valid": True, "closed": False},
            },
        }

    return reference, runtime_status


@contextlib.contextmanager
def matched_fixture(label):
    from georeuse.experiments.baseline_python_reference import PythonReferenceWitness, _origin
    from test_baseline_python_reference import fixture as reference_fixture

    geo = label == "georeuse"
    with fixture(cache=label == "cache", georeuse=geo, stable_action=True) as f:
        upstream = f.f.upstream
        book = candidate_python_book(f.f) if geo else reference_fixture()
        declared = {
            "initialize": (upstream, "initialize_model"),
            "save_rollout_video": (upstream, "save_rollout_video"),
            "video_installer": (runner, "_install_skip_rollout_video"),
        }
        for role, (module, name) in declared.items():
            original = getattr(module, name)
            book["endpoints"][role] = {"module": module.__name__, "name": name, "origin": _origin(original)}
            book["sources"].update(callable_source_pins(original))
        book["sources"].update(callable_source_pins(run_fake_setup, functools.wraps))
        with mock.patch.dict(sys.modules, {upstream.__name__: upstream}):
            witness = PythonReferenceWitness(book)
            try:
                consumption, runtime_status = consumption_fixture(f)
                options = {key: value for key, value in f.options.items() if key not in {
                    "enabled", "runtime_reader",
                }}
                options.update(
                    consumption_reference=consumption,
                    expected_setup_sources=private.private_source_pins(
                        upstream, f.endpoints, run_matched_private_case, runtime_status,
                    ),
                )
                components = f.f.openvla_utils if geo else SimpleNamespace()
                components.load_component_state_dict = f.original_loader
                modules = {
                    "experiments.robot.libero.run_libero_eval": upstream,
                    "experiments.robot.openvla_utils": components,
                    "transformers.modeling_utils": SimpleNamespace(load_state_dict=f.original_loader),
                    "baselines.vla_cache.run_libero_subset_eval": runner,
                }
                yield f, modules, options, witness, SimpleNamespace(read=f.reader, summary=runtime_status)
            finally:
                witness.close()


class PrivateBaselineEntryTests(unittest.TestCase):
    def test_matched_connection_binds_all_three_hook_scopes_and_restores_originals(self):
        for label in ("full-inference", "cache", "georeuse"):
            with self.subTest(label=label), matched_fixture(label) as (f, modules, options, witness, reader):
                upstream = f.f.upstream
                video = upstream.save_rollout_video
                phases = []
                self.assertEqual(run_matched_private_case(
                    modules, f.f.args, options, witness=witness, reader=reader,
                    read_roles=lambda values, cfg: None,
                    guard_initialize=lambda: phases.append("before"),
                    guard_runtime=lambda: phases.append("read"),
                ), 0)
                self.assertEqual(phases, ["before", "read", "read"])
                self.assertIs(upstream.save_rollout_video, video)
                self.assertIs(upstream.initialize_model, f.init)
                self.assertTrue(status(f)["checkpoint_consumption_verified"])
                entry = json.loads((f.f.root / "entry-status.json").read_bytes())
                if label == "georeuse":
                    self.assertIn("predict_action", entry["candidate_hook_bindings"])
                else:
                    self.assertEqual(entry["baseline_hook_bindings"], ["save_rollout_video"])
                    self.assertNotIn("candidate_hook_bindings", entry)
                ownership = json.loads((f.f.root / "matched-ownership-status.json").read_bytes())
                self.assertEqual(ownership["initializer_calls"], 1)
                self.assertEqual(ownership["private_reads_verified"], 2)
                self.assertEqual(ownership["errors"], [])

    def test_matched_connection_guard_failure_preserves_original_error_and_restores(self):
        with matched_fixture("full-inference") as (f, modules, options, witness, reader):
            error = RuntimeError("initialization guard rejected")
            video = f.f.upstream.save_rollout_video

            def refuse():
                raise error

            def unexpected():
                raise AssertionError("unexpected runtime read")

            with self.assertRaises(RuntimeError) as caught:
                run_matched_private_case(
                    modules, f.f.args, options, witness=witness, reader=reader,
                    read_roles=lambda values, cfg: None,
                    guard_initialize=refuse,
                    guard_runtime=unexpected,
                )
            self.assertIs(caught.exception, error)
            self.assertEqual(f.counts, {"init": 0, "load": 0, "reader": 0})
            self.assertIs(f.f.upstream.save_rollout_video, video)
            self.assertIs(f.f.upstream.initialize_model, f.init)

    def test_matched_connection_leaves_existing_evidence_root_untouched(self):
        with matched_fixture("full-inference") as (f, modules, options, witness, reader):
            f.f.root.mkdir()
            kept = f.f.root / "previous-result"
            kept.write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError, "Unique authorized matched evidence root"):
                run_matched_private_case(
                    modules, f.f.args, options, witness=witness, reader=reader,
                    read_roles=lambda values, cfg: None,
                    guard_initialize=lambda: self.fail("unexpected initializer"),
                    guard_runtime=lambda: self.fail("unexpected runtime read"),
                )
            self.assertEqual(list(f.f.root.iterdir()), [kept])
            self.assertEqual(kept.read_bytes(), b"preserve")

    def test_disabled_calls_original_without_inspection(self):
        sentinel = object()
        counts = []
        stub = SimpleNamespace(main=lambda: counts.append(1) or sentinel)
        for enabled in (False, None):
            self.assertIs(private.run_private_baseline_case(stub, enabled=enabled), sentinel)
        self.assertEqual(counts, [1, 1])

    def test_strict_boolean_optin(self):
        for enabled in (0, 1, [], "True"):
            with self.assertRaises(ValueError):
                private.run_private_baseline_case(object(), enabled=enabled)

    def test_candidate_scope_restores_original_model_for_both_private_reads(self):
        from georeuse.experiments.baseline_python_reference import PythonReferenceWitness, _origin

        with fixture(georeuse=True) as f:
            with self.assertRaisesRegex(ValueError, "Invalid case label"):
                invoke(f)
            self.assertEqual(f.counts, {"init": 0, "load": 0, "reader": 0})
            book = candidate_python_book(f.f)
            book["endpoints"]["initialize"] = {
                "module": f.f.upstream.__name__,
                "name": "initialize_model",
                "origin": _origin(f.init),
            }
            book["sources"].update(callable_source_pins(f.init, run_fake_setup))
            witness = PythonReferenceWitness(book)
            f.f.openvla_utils.load_component_state_dict = f.original_loader
            modules = {
                "experiments.robot.libero.run_libero_eval": f.f.upstream,
                "experiments.robot.openvla_utils": f.f.openvla_utils,
                "transformers.modeling_utils": SimpleNamespace(load_state_dict=f.original_loader),
            }
            python_reads, runtime_candidates = [], []
            scope = None

            def verify(candidate):
                nonlocal scope
                scope = candidate
                validate_python_ownership(witness, modules, None, candidate_hooks=scope)
                python_reads.append(f.counts["init"])

            def joined_reader(values, cfg):
                active_candidate = scope if scope.names else None
                runtime_candidates.append(active_candidate is not None)
                validate_python_ownership(witness, modules, None, candidate_hooks=active_candidate)
                return f.reader(values, cfg)

            try:
                f.options.update(
                    allow_georeuse=True, candidate_python_validator=verify,
                    runtime_reader=joined_reader,
                    expected_setup_sources=private.private_source_pins(
                        f.f.upstream, f.endpoints, joined_reader,
                    ),
                )
                self.assertEqual(invoke(f), 0)
                self.assertEqual(python_reads, [0, 1])
                self.assertEqual(runtime_candidates, [True, False])
                validate_python_ownership(witness, modules, None)
                foreign = functools.wraps(f.init)(lambda cfg: f.init(cfg))
                with mock.patch.object(f.f.upstream, "initialize_model", foreign):
                    with self.assertRaisesRegex(ValueError, "Unowned Python wrapper"):
                        validate_python_ownership(witness, modules, None)
                    self.assertIs(f.f.upstream.initialize_model, foreign)
            finally:
                witness.close()
            report = status(f)
            self.assertTrue(report["connection_evidence_valid"], report["connection_errors"])
            self.assertEqual(f.counts, {"init": 1, "load": 1, "reader": 2})
            self.assertEqual(f.f.setup_counts["predict"], 8)
            self.assertNotIn("predict_action", vars(f.values[0]))
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertIs(f.loader.load_file, f.original_loader)
            self.assertFalse(report["gpu_launch_authorized"])

    def test_full_and_cache_connection_original_actions_closed_status(self):
        for cache in (False, True):
            with self.subTest(cache=cache), fixture(cache) as f:
                self.assertEqual(invoke(f), 0)
                report = status(f)
                self.assertTrue(report["connection_evidence_valid"], report)
                self.assertTrue(report["root_capture"]["closed"])
                self.assertTrue(report["loader_calls"]["closed"])
                self.assertEqual(report["loader_calls"]["observed_calls"], 1)
                self.assertEqual(f.counts, {"init": 1, "load": 1, "reader": 2})
                self.assertIs(f.f.upstream.initialize_model, f.init)
                self.assertIs(f.loader.load_file, f.original_loader)
                for name in (
                    "stage1_exit_certified",
                    "full_backend_verified",
                    "checkpoint_consumption_verified",
                    "gpu_launch_authorized",
                ):
                    self.assertFalse(report[name])
                self.assertTrue((f.f.root / "private-post-setup.json").exists())
                self.assertTrue(
                    report["post_setup"]["file_effects"]["original_source_pins_unchanged"]
                )

    def test_opt_in_consumption_connection_joins_loader_and_installed_denominators(self):
        with fixture() as f:
            reference, runtime_status = consumption_fixture(f)
            f.options.update(
                runtime_status=runtime_status,
                consumption_reference=reference,
                expected_setup_sources=private.private_source_pins(
                    f.f.upstream, f.endpoints, f.reader, runtime_status
                ),
            )
            self.assertEqual(invoke(f), 0)
            report = status(f)
            self.assertTrue(report["connection_evidence_valid"], report)
            self.assertTrue(report["checkpoint_consumption_verified"], report)
            self.assertTrue(report["post_setup"]["consumption"]["checkpoint_consumption_verified"])
            self.assertEqual(
                report["post_setup"]["consumption"]["loader_counts"],
                reference["loader_counts"],
            )

    def test_installed_denominator_mismatch_blocks_policy_queries(self):
        with fixture() as f:
            reference, runtime_status = consumption_fixture(f, matched_delta=1)
            f.options.update(
                runtime_status=runtime_status,
                consumption_reference=reference,
                expected_setup_sources=private.private_source_pins(
                    f.f.upstream, f.endpoints, f.reader, runtime_status
                ),
            )
            with self.assertRaisesRegex(ValueError, "Installed policy weights differ"):
                invoke(f)
            self.assertEqual(f.f.counters["actions"], 0)
            self.assertFalse(status(f)["checkpoint_consumption_verified"])

    def test_consumption_connection_rejects_unpaired_status_or_reference_before_hooks(self):
        with fixture() as f:
            reference, _ = consumption_fixture(f)
            f.options["consumption_reference"] = reference
            with self.assertRaisesRegex(ValueError, "supplied together"):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)
            self.assertIs(f.loader.load_file, f.original_loader)

    def test_original_actions_rng_counters_and_args_match_uninstrumented(self):
        outcomes = []
        for enabled in (False, True):
            random.seed(703)
            with fixture() as f:
                before = vars(f.f.args).copy()
                result = invoke(f) if enabled else private.run_private_baseline_case(runner)
                outcomes.append(
                    (
                        result,
                        dict(f.f.counters),
                        [(r[0].values, r[1:]) for r in f.f.results],
                        random.getstate(),
                        f.f.rng.getstate(),
                    )
                )
                self.assertEqual(vars(f.f.args), before)
        self.assertEqual(outcomes[0], outcomes[1])

    def test_original_checkpoint_path_rejects_before_init(self):
        with fixture() as f:
            f.f.args.pretrained_checkpoint = Path(f.prepared["plan"]["source"])
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertFalse(f.f.root.exists())

    def test_shared_roots_reject_before_hooks(self):
        with fixture() as f:
            with self.assertRaises(ValueError):
                private.checked_prepared(
                    f.prepared, Path(f.prepared["plan"]["staging_root"]) / "evidence"
                )
            self.assertEqual(f.counts["init"], 0)

    def test_changed_source_or_prepared_copy_rejects_before_init(self):
        for target in ("original", "private"):
            with self.subTest(target=target), fixture() as f:
                root = Path(f.prepared["plan"]["source"]) if target == "original" else f.checkpoint
                (root / "weights.safetensors").write_bytes(b"CHANGED")
                with self.assertRaises(ValueError):
                    invoke(f)
                self.assertEqual(f.counts["init"], 0)
                self.assertIs(f.f.upstream.initialize_model, f.init)

    def test_bad_source_pins_reject_before_hooks(self):
        with fixture() as f:
            f.options["expected_setup_sources"] = {}
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)
            self.assertIs(f.loader.load_file, f.original_loader)

    def test_changed_model_logic_source_rejects_before_hooks(self):
        with fixture() as f:
            Path(f.model_sources["modeling_prismatic.py"]["path"]).write_bytes(b"FOREIGN SOURCE")
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertIs(f.loader.load_file, f.original_loader)

    def test_shared_storage_copy_rejects_before_initialization(self):
        with fixture() as f:
            extra = f.checkpoint.parent / "shared-weights"
            extra.hardlink_to(f.checkpoint / "weights.safetensors")
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)

    def test_loader_requirements_cannot_bind_original_checkpoint(self):
        with fixture() as f:
            f.options["loader_requirements"]["fake-shard"] = {
                str(Path(f.prepared["plan"]["source"]) / "weights.safetensors"): (1, 1)
            }
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)
            self.assertIs(f.f.upstream.initialize_model, f.init)

    def test_independent_manifest_must_include_actual_returned_root_sources(self):
        with fixture() as f:
            f.options["expected_runtime_sources"] = function_pins(private.run_private_baseline_case)
            with self.assertRaisesRegex(ValueError, "omits initialized root"):
                invoke(f)
            self.assertEqual(f.counts["reader"], 0)
            self.assertEqual(f.f.counters["actions"], 0)
            self.assertFalse(status(f)["connection_evidence_valid"])

    def test_missing_loader_completion_blocks_queries_and_restores(self):
        with fixture(load=False) as f:
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["reader"], 0)
            self.assertEqual(f.f.counters["actions"], 0)
            self.assertFalse(status(f)["connection_evidence_valid"])
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertIs(f.loader.load_file, f.original_loader)

    def test_missing_original_setup_effects_blocks_queries(self):
        with fixture(setup=False) as f:
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.f.counters["actions"], 0)
            self.assertEqual(f.counts["reader"], 0)
            self.assertFalse(status(f)["connection_evidence_valid"])

    def test_wrong_loaded_sources_blocks_queries(self):
        with fixture() as f:

            def wrong_reader(values, cfg):
                return {}

            f.options["runtime_reader"] = wrong_reader
            f.options["expected_setup_sources"] = private.private_source_pins(
                f.f.upstream, f.endpoints, wrong_reader
            )
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.f.counters["actions"], 0)
            self.assertFalse(status(f)["connection_evidence_valid"])

    def test_original_initialization_error_identity_cleanup_negative_evidence(self):
        error = RuntimeError("FAKE original init failure")
        with fixture(init_error=error) as f:
            with self.assertRaises(RuntimeError) as caught:
                invoke(f)
            self.assertIs(caught.exception, error)
            self.assertEqual(f.counts["init"], 1)
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertIs(f.loader.load_file, f.original_loader)
            self.assertFalse(status(f)["connection_evidence_valid"])

    def test_original_action_error_identity_cleanup(self):
        error = RuntimeError("FAKE original action failure")
        with fixture(action_error=error) as f:
            with self.assertRaises(RuntimeError) as caught:
                invoke(f)
            self.assertIs(caught.exception, error)
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertFalse(status(f)["connection_evidence_valid"])

    def test_existing_evidence_root_unchanged_no_init(self):
        with fixture() as f:
            f.f.root.mkdir()
            marker = f.f.root / "marker"
            marker.write_bytes(b"KEEP")
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(marker.read_bytes(), b"KEEP")
            self.assertEqual(f.counts["init"], 0)

    def test_config_binding_rejects_before_hooks(self):
        with fixture() as f:
            f.options["expected_init_config"]["seed"] = 11
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)

    def test_callback_and_enabled_overrides_reject(self):
        with fixture() as f:
            f.options["loaded_runtime_sources"] = lambda: {}
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)

    def test_actual_cfg_checkpoint_guard_precedes_original_writes(self):
        with fixture() as f:
            original = Path(f.prepared["plan"]["source"])

            def change_cfg(cfg):
                cfg.pretrained_checkpoint = str(original)

            f.f.upstream.validate_config = change_cfg
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)
            self.assertEqual(f.f.counters["actions"], 0)
            self.assertFalse(status(f)["connection_evidence_valid"])
            self.assertIs(f.f.upstream.initialize_model, f.init)

    def test_actual_cfg_quantization_guard_precedes_original(self):
        with fixture() as f:

            def change_cfg(cfg):
                cfg.load_in_8bit = True

            f.f.upstream.validate_config = change_cfg
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.counts["init"], 0)

    def test_foreign_initializer_replacement_preserved_on_close(self):
        with fixture() as f:
            c = controller(f)

            def foreign(cfg):
                return None

            f.f.upstream.initialize_model = foreign
            c.close()
            self.assertIs(f.f.upstream.initialize_model, foreign)
            self.assertFalse(c.summary()["valid"])
            self.assertIs(f.loader.load_file, f.original_loader)

    def test_foreign_loader_replacement_preserved_on_close(self):
        with fixture() as f:
            c = controller(f)

            def foreign(path, *, unchanged=None):
                return None

            f.loader.load_file = foreign
            c.close()
            self.assertIs(f.loader.load_file, foreign)
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertFalse(c.summary()["valid"])

    def test_partial_install_rollback_restores_owned_initializer(self):
        with fixture() as f:
            error = RuntimeError("FAKE installation failure")
            with mock.patch.object(private, "install_checkpoint_calls", side_effect=error):
                with self.assertRaises(RuntimeError) as caught:
                    controller(f)
            self.assertIs(caught.exception, error)
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertIs(f.loader.load_file, f.original_loader)

    def test_closed_alias_delegates_and_releases_runtime_reader(self):
        with fixture() as f:
            c = controller(f)
            alias = f.f.upstream.initialize_model
            c.close()
            c.close()
            cfg = SimpleNamespace(pretrained_checkpoint=f.checkpoint)
            self.assertIs(alias(cfg), f.values)
            self.assertEqual(f.counts["init"], 1)
            self.assertIsNone(c._reader)
            self.assertIsNone(c._reader_bindings)
            self.assertIsNone(c._capture._components)
            with self.assertRaises(ValueError):
                c.sources()

    def test_unplanned_post_query_weight_mutation_invalidates_not_original_return(self):
        with fixture() as f:
            original_episode = f.f.upstream.run_episode

            @functools.wraps(original_episode)
            def changed_episode(*args, **kwargs):
                result = original_episode(*args, **kwargs)
                (f.checkpoint / "weights.safetensors").write_bytes(b"CHANGED AFTER QUERY")
                return result

            f.f.upstream.run_episode = changed_episode
            self.assertEqual(invoke(f), 0)
            report = status(f)
            self.assertTrue(report["entry_evidence_valid"])
            self.assertFalse(report["connection_evidence_valid"])
            self.assertEqual(f.f.counters["actions"], 8)
            self.assertEqual(f.counts["reader"], 1)

    def test_reader_file_effect_changes_block_queries_without_repair(self):
        for effect in ("mutation", "addition"):
            with self.subTest(effect=effect), fixture() as f:
                previous = f.reader
                name = "weights.safetensors" if effect == "mutation" else "unexpected-file"

                reader = effect_reader(f.checkpoint, name, previous)

                f.options["runtime_reader"] = reader
                f.options["expected_setup_sources"] = private.private_source_pins(
                    f.f.upstream, f.endpoints, reader
                )
                with self.assertRaisesRegex(ValueError, "reader changed"):
                    invoke(f)
                self.assertEqual(f.f.counters["actions"], 0)
                self.assertFalse(status(f)["connection_evidence_valid"])
                self.assertTrue((f.checkpoint / name).exists())

    def test_reader_config_changes_block_queries_without_repair(self):
        with fixture() as f:
            previous = f.reader

            def reader(values, cfg):
                result = previous(values, cfg)
                cfg.load_in_4bit = True
                return result

            f.options["runtime_reader"] = reader
            f.options["expected_setup_sources"] = private.private_source_pins(
                f.f.upstream, f.endpoints, reader
            )
            with self.assertRaisesRegex(ValueError, "config mismatch"):
                invoke(f)
            self.assertEqual(f.f.counters["actions"], 0)
            self.assertFalse(status(f)["connection_evidence_valid"])

    def test_runtime_reader_code_identity_revalidated(self):
        with fixture() as f:
            c = controller(f)
            cfg = SimpleNamespace(**f.config, pretrained_checkpoint=str(f.checkpoint))
            saved = f.reader.__code__
            try:
                self.assertIs(f.f.upstream.initialize_model(cfg), f.values)
                f.reader.__code__ = saved.replace(co_name="foreign_code")
                with self.assertRaisesRegex(ValueError, "Runtime reader"):
                    c.sources()
                self.assertFalse(c.summary()["valid"])
            finally:
                f.reader.__code__ = saved
                c.close()

    def test_active_close_rejects_during_runtime_reader_without_repair(self):
        with fixture() as f:
            box = {}
            previous = f.reader

            def reader(values, cfg):
                try:
                    box["controller"].close()
                except ValueError:
                    box["rejected"] = True
                else:
                    raise AssertionError("Active close allowed")
                return previous(values, cfg)

            f.reader = reader
            f.options["expected_setup_sources"] = private.private_source_pins(
                f.f.upstream, f.endpoints, reader
            )
            c = controller(f)
            box["controller"] = c
            try:
                cfg = SimpleNamespace(**f.config, pretrained_checkpoint=str(f.checkpoint))
                f.f.upstream.initialize_model(cfg)
                self.assertTrue(c.sources())
                self.assertTrue(box["rejected"])
                self.assertFalse(c.closed)
            finally:
                c.close()

    def test_status_write_failure_preserves_original_policy_error(self):
        error = RuntimeError("FAKE policy failure preserved")
        with fixture(action_error=error) as f:
            original_write = private.write_json

            def write(path, value):
                if path.name == "private-entry-status.json":
                    raise OSError("FAKE status disk failure")
                return original_write(path, value)

            with mock.patch.object(private, "write_json", side_effect=write):
                with self.assertRaises(RuntimeError) as caught:
                    invoke(f)
            self.assertIs(caught.exception, error)
            self.assertIs(f.f.upstream.initialize_model, f.init)

    def test_status_write_failure_after_completed_policy_is_fatal(self):
        with fixture() as f:
            original_write = private.write_json

            def write(path, value):
                if path.name == "private-entry-status.json":
                    raise OSError("FAKE status disk failure")
                return original_write(path, value)

            with mock.patch.object(private, "write_json", side_effect=write):
                with self.assertRaises(OSError):
                    invoke(f)
            self.assertEqual(f.f.counters["actions"], 8)
            self.assertIs(f.f.upstream.initialize_model, f.init)

    def test_cleanup_failure_still_restores_other_owned_hooks(self):
        with fixture() as f:
            c = controller(f)
            original_close = c._loaders.close
            error = OSError("FAKE loader close failure")
            try:
                with mock.patch.object(c._loaders, "close", side_effect=error):
                    with self.assertRaises(OSError) as caught:
                        c.close()
                self.assertIs(caught.exception, error)
                self.assertIs(f.f.upstream.initialize_model, f.init)
                self.assertTrue(c._capture.closed)
                self.assertFalse(c.summary()["valid"])
                self.assertFalse(c.summary()["loader_calls"]["closed"])
            finally:
                original_close()

    def test_cleanup_failure_does_not_mask_original_policy_error(self):
        error = RuntimeError("FAKE policy failure")
        original_close = private.PrivateSetup.close

        def fail_after_close(c):
            original_close(c)
            raise OSError("FAKE cleanup failure")

        with fixture(action_error=error) as f:
            with mock.patch.object(private.PrivateSetup, "close", fail_after_close):
                with self.assertRaises(RuntimeError) as caught:
                    invoke(f)
            self.assertIs(caught.exception, error)
            self.assertIs(f.f.upstream.initialize_model, f.init)
            self.assertFalse(status(f)["connection_evidence_valid"])
            self.assertTrue(status(f)["connection_errors"])


if __name__ == "__main__":
    unittest.main()
