import contextlib
import dataclasses
import functools
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from test_baseline_query_timing import ROOT, fixture

from baselines.vla_cache import run_libero_subset_eval as runner
from baselines.vla_cache.run_libero_baseline_timing import (
    CANDIDATE_MODE,
    WRIST_THRESHOLDS,
    checked_pins,
    function_pins,
    run_baseline_case,
)
from georeuse.experiments.baseline_query_timing import (
    loaded_function_pins,
    state_fingerprint,
)


@contextlib.contextmanager
def entry_fixture(cache=False, *, action_error=None, georeuse=False, candidate_model=None):
    with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
        parent = Path(directory)
        root = parent / "evidence"
        checkpoint = parent / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "weights.bin").write_bytes(b"FAKE CPU-only checkpoint")
        (checkpoint / "config.json").write_text("{}")
        upstream, _, suite, states, counters, results, rng = fixture(
            cache=cache, action_error=action_error
        )
        suite.n_tasks = 2
        upstream.benchmark = SimpleNamespace(
            get_benchmark_dict=lambda: {"libero_spatial": lambda: suite}
        )
        fields = [
            "use_vla_cache",
            "pretrained_checkpoint",
            "task_suite_name",
            "num_trials_per_task",
            "num_steps_wait",
            "env_img_res",
            "local_log_dir",
            "use_wandb",
            "seed",
            "num_open_loop_steps",
            "load_in_8bit",
            "load_in_4bit",
            "run_id_note",
        ]
        upstream.GenerateConfig = dataclasses.make_dataclass(
            "FakeConfig",
            [(name, object) for name in fields]
            + [
                ("initial_states_path", str, dataclasses.field(default="DEFAULT")),
                ("model_family", str, dataclasses.field(default="openvla")),
            ],
        )
        original_action = upstream.get_action
        setup_counts = {"initialize": 0, "log": 0, "runtime_read": 0}
        handles = []

        class CandidateModel:
            def predict_action(self, value):
                return value

        if georeuse and candidate_model is None:
            candidate_model = CandidateModel()

        def initialize_model(cfg):
            setup_counts["initialize"] += 1
            if georeuse:
                return candidate_model, None, None, None, None

            @functools.wraps(original_action)
            def after_setup(*args, **kwargs):
                return original_action(*args, **kwargs)

            upstream.get_action = after_setup
            return object(), None, None, None, None

        def setup_logging(cfg):
            setup_counts["log"] += 1
            path = Path(cfg.local_log_dir) / "fake-run.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("x")
            handles.append(handle)
            return handle, str(path), "fake-run"

        def loaded_runtime_sources():
            self_source = Path(__file__).resolve()
            if setup_counts["initialize"] != 1:
                raise ValueError("Runtime pin discovery precedes model setup")
            setup_counts["runtime_read"] += 1
            return {str(self_source): hashlib.sha256(self_source.read_bytes()).hexdigest()}

        upstream.initialize_model = initialize_model
        upstream.setup_logging = setup_logging
        upstream.validate_config = lambda cfg: None
        upstream.set_seed_everywhere = lambda seed: None
        upstream.get_image_resize_size = lambda cfg: 224
        args = SimpleNamespace(
            openvla_oft_dir=parent,
            pretrained_checkpoint=checkpoint,
            local_log_dir=root / "logs",
            use_vla_cache=cache,
            seed=7,
            task_ids=[0, 1],
            num_trials_per_task=2,
            task_suite_name="libero_spatial",
            georeuse_cache_mode="off",
            temporal_frame_protocol="faithful-upstream",
            save_rollout_videos=False,
            run_id_note=None,
            load_in_8bit=False,
            load_in_4bit=False,
            env_img_res=256,
            num_steps_wait=10,
            num_open_loop_steps=8,
            wrist_risk_max_reuse_rate=0.6,
            wrist_risk_max_transport_rate=0.6,
            wrist_risk_max_collision_rate=0.2,
            wrist_risk_max_mean_pixel_displacement_px=64.0,
            wrist_risk_min_valid_correspondence_rate=0.5,
            vla_cache_selection_trace_detail="none",
            vla_cache_geometry_trace_detail="none",
            vla_cache_geometry_timing_trace_detail="none",
            kv_transport_trace_detail="none",
        )
        for name in (
            "temporal_frame_trace",
            "cache_slot_trace",
            "vision_boundary_trace",
            "decoder_boundary_trace",
            "frame_coherence_trace",
            "sensor_origin_trace",
            "vla_cache_selection_trace",
            "vla_cache_geometry_trace",
        ):
            setattr(args, name, None)
        query_pins = loaded_function_pins(upstream)
        query_pins.update(function_pins(initialize_model))
        case = {
            "label": "cache" if cache else "full-inference",
            "seed": 7,
            "use_vla_cache": cache,
            "task_ids": [0, 1],
            "num_trials_per_task": 2,
            "initial_state_indices": [0, 1],
            "episode_records": 4,
            "temporal_frame_protocol": "faithful-upstream",
            "georeuse_cache_mode": "off",
        }
        runtime_pins = function_pins(loaded_runtime_sources)
        pins = {
            str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in checkpoint.iterdir()
        }
        state_file = parent / "initial-states.json"
        state_file.write_text(json.dumps([state.values for state in states]))
        pins[str(state_file)] = hashlib.sha256(state_file.read_bytes()).hexdigest()
        ticks = iter(range(0, 100_000_000, 1_000_000))
        options = {
            "enabled": True,
            "case": case,
            "evidence_root": root,
            "expected_entry_sources": function_pins(
                runner.main, setup_logging, loaded_runtime_sources
            ),
            "expected_query_sources": query_pins,
            "input_file_pins": pins,
            "initial_state_files": {str(task): str(state_file) for task in (0, 1)},
            "expected_states": {
                str(task): [state_fingerprint(state) for state in states] for task in (0, 1)
            },
            "expected_runtime_sources": runtime_pins,
            "loaded_runtime_sources": loaded_runtime_sources,
            "synchronize": lambda: None,
            "clock": lambda: next(ticks),
        }
        previous_cwd = Path.cwd()
        previous_path = list(sys.path)
        try:
            with (
                mock.patch.object(runner, "parse_args", return_value=args),
                mock.patch.object(runner, "_import_upstream", return_value=upstream),
                mock.patch.object(runner, "import_module", return_value=SimpleNamespace()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                yield SimpleNamespace(
                    args=args,
                    upstream=upstream,
                    options=options,
                    root=root,
                    parent=parent,
                    setup_counts=setup_counts,
                    counters=counters,
                    results=results,
                    rng=rng,
                    original_setup=setup_logging,
                    original_action=original_action,
                    handles=handles,
                    candidate_model=candidate_model,
                )
        finally:
            os.chdir(previous_cwd)
            sys.path[:] = previous_path
            for handle in handles:
                if not handle.closed:
                    handle.close()


def invoke(fixture):
    return run_baseline_case(runner, fixture.upstream, fixture.args, **fixture.options)


@contextlib.contextmanager
def georeuse_entry_fixture(*, modify_on_first_episode=None, candidate_model=None):
    import numpy as np

    from georeuse.experiments.temporal_frame_protocol import TemporalFrameProtocol
    from georeuse.experiments.vla_cache_rollout_geometry import SameFrameGeometryTracer

    with entry_fixture(cache=True, georeuse=True, candidate_model=candidate_model) as f:
        geometry = runner._install_same_frame_geometry_trace
        frames = []
        fake_envs = []
        f.original_env = f.upstream.get_libero_env
        f.original_video = f.upstream.save_rollout_video
        def selection_original(*args, **kwargs):
            raise AssertionError("The installed condition owns selection in this fixture")

        f.original_selection = selection_original
        f.openvla_utils = ModuleType("experiments.robot.openvla_utils")
        f.openvla_utils.task_relevant_selection = f.original_selection
        f.env_options = fake_envs
        f.setup_counts["predict"] = 0
        original_reader = f.options["loaded_runtime_sources"]

        def require_original_prediction():
            assert "predict_action" not in vars(f.candidate_model)
            return original_reader()

        f.options["loaded_runtime_sources"] = require_original_prediction
        cache_utils = SimpleNamespace(
            token_attention_merge=lambda *a, **k: [],
            get_top_attention_patches=lambda score, top_k: [1],
        )

        class FakeEnv:
            def __init__(self, **options):
                fake_envs.append(options)

            def seed(self, seed):
                assert seed == 0

        suite = f.upstream.benchmark.get_benchmark_dict()["libero_spatial"]()
        suite.get_task = lambda task_id: SimpleNamespace(
            language="fixture task", problem_folder="fixture", bddl_file="fixture.bddl",
        )

        def fake_import(name):
            if name == "experiments.robot.openvla_utils":
                return f.openvla_utils
            if name == "experiments.robot.vla_cache_utils":
                return cache_utils
            raise ValueError(f"unexpected fixture import: {name}")

        def capture(tracer):
            frames.append(tracer._query_index)
            return {}

        def run_episode(
            cfg, env, task_description, model, resize_size, processor,
            action_head, proprio_projector, noisy_action_projector, initial_state, log_file,
        ):
            f.counters["reset"] += 1
            f.counters["set_init"] += 1
            if modify_on_first_episode is not None and f.counters["reset"] == 1:
                modify_on_first_episode(f)
            cache = None
            for query in range(2):
                frame = np.array([query], dtype=np.uint8)
                obs = {"full_image": frame, "wrist_image": frame, "prev_images": [frame, frame]}
                returned = f.upstream.get_action(cfg, model, obs, task_description, last_caches=cache)
                cache = returned[1]
                if f.openvla_utils.task_relevant_selection is not f.original_selection:
                    assert f.openvla_utils.task_relevant_selection(None, None, [0, 1]) == (
                        None, [1],
                    )
                assert "predict_action" in vars(model)
                assert model.predict_action(model) is model
                f.setup_counts["predict"] += 1
            return initial_state.values[0] == 1, [], [], {
                "episode_time": 1, "episode_step": 2,
                "episode_task_static_tokens_primary": 0,
                "episode_task_static_tokens_wrist": 0,
            }

        f.upstream.run_episode = run_episode
        case = f.options["case"]
        case.update(
            label="georeuse",
            georeuse_cache_mode=CANDIDATE_MODE,
            temporal_frame_protocol="cache-epoch",
            defer_geometry_correspondence=True,
            geometry_depth_tolerance_m=0.03,
            kv_transport_start_layer=2,
            wrist_risk_policy={
                key: getattr(f.args, f"wrist_risk_{key}") for key in WRIST_THRESHOLDS
            },
        )
        for key in (
            "georeuse_cache_mode", "temporal_frame_protocol", "defer_geometry_correspondence",
            "geometry_depth_tolerance_m", "kv_transport_start_layer",
        ):
            setattr(f.args, key, case[key])
        f.args.vla_cache_geometry_trace = f.root / "geometry.jsonl"
        f.options["expected_query_sources"].update(
            function_pins(TemporalFrameProtocol.wrap_action, geometry)
        )
        with (
            mock.patch.object(SameFrameGeometryTracer, "_capture_current_frames", capture),
            mock.patch.object(runner, "import_module", side_effect=fake_import),
            mock.patch.dict(sys.modules, {
                f.upstream.__name__: f.upstream,
                f.openvla_utils.__name__: f.openvla_utils,
                "libero.libero": SimpleNamespace(get_libero_path=lambda _: str(f.parent)),
                "libero.libero.envs": SimpleNamespace(OffScreenRenderEnv=FakeEnv),
            }),
        ):
            yield f, frames


def candidate_python_book(f):
    from test_baseline_python_reference import fixture as original_book

    from georeuse.experiments import temporal_frame_protocol
    from georeuse.experiments.baseline_python_reference import _origin

    book = original_book()
    exports = {
        "get_action": (f.upstream, "get_action"),
        "get_libero_env": (f.upstream, "get_libero_env"),
        "save_rollout_video": (f.upstream, "save_rollout_video"),
        "task_relevant_selection": (f.openvla_utils, "task_relevant_selection"),
        "geometry_installer": (runner, "_install_same_frame_geometry_trace"),
        "selection_installer": (runner, "_install_vla_cache_selection_trace"),
        "video_installer": (runner, "_install_skip_rollout_video"),
    }
    for label, (module, name) in exports.items():
        function = getattr(module, name)
        book["endpoints"][label] = {
            "module": module.__name__, "name": name, "origin": _origin(function),
        }
    book["endpoints"]["temporal_action_factory"] = {
        "module": temporal_frame_protocol.__name__,
        "name": "TemporalFrameProtocol.wrap_action",
        "origin": _origin(temporal_frame_protocol.TemporalFrameProtocol.wrap_action),
    }
    for filename in (
        __file__, ROOT / "tests/test_baseline_query_timing.py",
        runner.__file__, temporal_frame_protocol.__file__, functools.__file__,
    ):
        path = Path(filename).resolve()
        book["sources"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return book


class BaselinePinStreamingTests(unittest.TestCase):
    @contextlib.contextmanager
    def recorded_reads(self, target, after_first=None):
        original_open = Path.open
        sizes = []

        class Reader:
            def __init__(self, handle):
                self.handle = handle

            def __enter__(self):
                self.handle.__enter__()
                return self

            def __exit__(self, *args):
                return self.handle.__exit__(*args)

            def read(self, size):
                sizes.append(size)
                value = self.handle.read(size)
                if len(sizes) == 1 and after_first is not None:
                    after_first()
                return value

        def open_file(path, *args, **kwargs):
            handle = original_open(path, *args, **kwargs)
            if path == target and args == ("rb",):
                return Reader(handle)
            return handle

        with mock.patch.object(Path, "open", open_file):
            yield sizes

    def test_shard_reads_bounded_chunks_without_read_bytes(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            path = Path(directory) / "fake-shard"
            content = b"x" * (8 * 1024 * 1024) + b"final-chunk"
            path.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            with (
                self.recorded_reads(path) as sizes,
                mock.patch.object(Path, "read_bytes", side_effect=AssertionError),
            ):
                checked_pins({str(path): digest})
            self.assertEqual(sizes, [8 * 1024 * 1024] * 3)

    def test_empty_and_multiple_files_match_independent_hashes(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            pins = {}
            for index, content in enumerate((b"", b"second file")):
                path = Path(directory) / str(index)
                path.write_bytes(content)
                pins[str(path)] = hashlib.sha256(content).hexdigest()
            checked_pins(pins)

    def test_content_mutation_during_hash_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            path = Path(directory) / "input"
            path.write_bytes(b"original")
            digest = hashlib.sha256(b"original").hexdigest()
            with self.recorded_reads(path, lambda: path.write_bytes(b"changed length")):
                with self.assertRaisesRegex(ValueError, "changed during hashing"):
                    checked_pins({str(path): digest})

    def test_same_content_path_replacement_during_hash_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            path = Path(directory) / "input"
            replacement = Path(directory) / "replacement"
            path.write_bytes(b"same")
            replacement.write_bytes(b"same")
            digest = hashlib.sha256(b"same").hexdigest()
            with self.recorded_reads(path, lambda: replacement.replace(path)):
                with self.assertRaisesRegex(ValueError, "changed during hashing"):
                    checked_pins({str(path): digest})

    def test_read_failure_propagates_without_fallback(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            path = Path(directory) / "input"
            path.write_bytes(b"input")
            error = OSError("read failed")
            with mock.patch.object(Path, "open", side_effect=error):
                with self.assertRaises(OSError) as actual:
                    checked_pins({str(path): hashlib.sha256(b"input").hexdigest()})
            self.assertIs(actual.exception, error)

    def test_malformed_pin_rejected_before_read(self):
        for pins in ({}, {"relative": "0" * 64}, {str(ROOT / "input"): "bad"}):
            with self.subTest(pins=pins), mock.patch.object(Path, "open") as opened:
                with self.assertRaises(ValueError):
                    checked_pins(pins)
                opened.assert_not_called()


class BaselineTimingEntryTests(unittest.TestCase):
    def test_observer_control_uses_the_same_policy_with_and_without_timing(self):
        import numpy as np
        import torch

        from analysis.stage1_observer_control_capture import ObserverControlCapture, compare_control

        arms = []
        for mode in ("off", "on"):
            with self.subTest(mode=mode), entry_fixture(cache=True) as f:
                def predict(cache):
                    cache["past_key_values"].key_cache[0].add_(1)
                    return np.array([[1.0, 2.0]], dtype=np.float32)

                def get_action(cfg, model, obs, task_label, *, last_caches=None):
                    cache = last_caches
                    if cache is None:
                        cache = {
                            "past_key_values": SimpleNamespace(
                                key_cache=[torch.zeros(2, dtype=torch.bfloat16)],
                                value_cache=[torch.zeros(2, dtype=torch.bfloat16)],
                            ),
                            "attentions": (torch.zeros(2),),
                        }
                    obs["state"] = obs["state"] + 1
                    return predict(cache), cache, [], {
                        "num_static_tokens_primary": 0, "num_static_tokens_wrist": 0,
                    }

                def run_episode(
                    cfg, env, task_description, model, resize_size, processor, action_head,
                    proprio_projector, noisy_action_projector, initial_state, log_file,
                ):
                    cache = None
                    for query in range(2):
                        rgb = np.full((2, 2, 3), query, dtype=np.uint8)
                        inputs = {"full_image": rgb, "wrist_image": rgb,
                                  "state": np.zeros(8), "prev_images": [rgb, rgb]}
                        _, cache, _, _ = f.upstream.get_action(
                            cfg, model, inputs, task_description, last_caches=cache,
                        )
                    return True, [], [], {
                        "episode_time": 1, "episode_step": 2,
                        "episode_task_static_tokens_primary": 0,
                        "episode_task_static_tokens_wrist": 0,
                    }

                def initialize_model(cfg):
                    f.setup_counts["initialize"] += 1
                    return object(), None, None, None, None

                f.upstream.get_action = get_action
                f.upstream.run_episode = run_episode
                f.upstream.initialize_model = initialize_model
                f.args.task_ids = [0]
                f.args.num_trials_per_task = 1
                f.options["case"].update(
                    task_ids=[0], num_trials_per_task=1, initial_state_indices=[0], episode_records=1,
                )
                f.options["initial_state_files"].pop("1")
                f.options["expected_states"].pop("1")
                f.options["expected_states"]["0"] = f.options["expected_states"]["0"][:1]
                f.options["expected_query_sources"] = loaded_function_pins(f.upstream)
                f.options["candidate_python_validator"] = lambda hooks: None
                f.options["observer_control"] = ObserverControlCapture(get_action, predict, torch, mode)
                self.assertEqual(invoke(f), 0)
                record = json.loads((f.root / "observer-control-capture.json").read_bytes())
                self.assertTrue(record["valid"], record)
                self.assertIs(f.upstream.get_action, get_action)
                self.assertIsNone(sys.getprofile())
                self.assertNotEqual(record["queries"][0]["cache"], record["queries"][1]["cache"])
                arms.append(record)
        self.assertTrue(compare_control(*arms)["exact_parity"])
        arms[1]["queries"][1]["cache"]["keys"][0]["sha256"] = "0" * 64
        self.assertEqual(compare_control(*arms)["different_query_indices"], [1])
        self.assertFalse(compare_control(*arms)["exact_parity"])

    def test_candidate_installed_exports_bind_to_independent_python_book(self):
        from georeuse.experiments.baseline_python_reference import PythonReferenceWitness

        with georeuse_entry_fixture() as (f, _):
            witness = PythonReferenceWitness(candidate_python_book(f))
            reads = []

            def verify(scope):
                wrappers = scope.source_bound_wrappers(f.upstream, f.openvla_utils, witness)
                self.assertEqual(len(wrappers), 5)
                witness.validate(owned_wrappers=wrappers)
                reads.append(f.setup_counts["initialize"])

            try:
                f.options.update(allow_georeuse=True, candidate_python_validator=verify)
                self.assertEqual(invoke(f), 0)
                self.assertEqual(reads, [0, 1])
                witness.validate()
                status = json.loads((f.root / "entry-status.json").read_text())
                self.assertTrue(status["evidence_valid"], status["errors"])
            finally:
                witness.close()

    def test_candidate_wrong_original_or_factory_rejects_before_initialization(self):
        from georeuse.experiments.baseline_python_reference import PythonReferenceWitness

        for wrong, replacement, reason in (
            ("task_relevant_selection", "get_libero_env", "original differs.*task_relevant_selection"),
            ("selection_installer", "video_installer", "factory/predecessor differs.*task_relevant_selection"),
        ):
            with self.subTest(wrong=wrong), georeuse_entry_fixture() as (f, _):
                book = candidate_python_book(f)
                book["endpoints"][wrong] = book["endpoints"][replacement]
                witness = PythonReferenceWitness(book)

                def verify(scope):
                    wrappers = scope.source_bound_wrappers(f.upstream, f.openvla_utils, witness)
                    witness.validate(owned_wrappers=wrappers)

                try:
                    f.options.update(allow_georeuse=True, candidate_python_validator=verify)
                    with self.assertRaisesRegex(ValueError, reason):
                        invoke(f)
                    self.assertEqual(f.setup_counts["initialize"], 0)
                    self.assertIs(f.openvla_utils.task_relevant_selection, f.original_selection)
                    self.assertIs(f.upstream.get_action, f.original_action)
                finally:
                    witness.close()

    def test_candidate_uses_common_entry_with_real_action_composition(self):
        with georeuse_entry_fixture() as (f, frames):
            with self.assertRaisesRegex(ValueError, "Invalid case label"):
                invoke(f)
            self.assertFalse(f.root.exists())
            self.assertEqual(f.setup_counts["initialize"], 0)

            f.options["allow_georeuse"] = True
            self.assertEqual(invoke(f), 0)
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertTrue(status["evidence_valid"], status["errors"])
            report = json.loads((f.root / "timing-report.json").read_text())
            self.assertEqual(report["label"], "georeuse")
            self.assertEqual(report["episode_records"], 4)
            self.assertEqual(report["successes"], 2)
            self.assertEqual(report["warmed_queries"]["queries"], 3)
            self.assertEqual(len(frames), 8)
            self.assertEqual(f.counters, {"reset": 4, "set_init": 4, "actions": 8})
            self.assertEqual(f.setup_counts["predict"], 8)
            self.assertTrue(all(options["camera_depths"] for options in f.env_options))
            self.assertFalse((f.root / "geometry.jsonl").exists())
            self.assertEqual(status["candidate_hook_bindings"], [
                "get_action", "get_libero_env", "predict_action",
                "save_rollout_video", "task_relevant_selection",
            ])
            self.assertIs(f.upstream.get_action, f.original_action)
            self.assertIs(f.upstream.get_libero_env, f.original_env)
            self.assertIs(f.upstream.save_rollout_video, f.original_video)
            self.assertIs(f.openvla_utils.task_relevant_selection, f.original_selection)
            self.assertNotIn("predict_action", vars(f.candidate_model))

    def test_candidate_partial_setup_restores_hooks_and_preserves_original_error(self):
        error = RuntimeError("policy setup failed")

        def fail(cfg):
            raise error

        with georeuse_entry_fixture() as (f, _):
            f.options["allow_georeuse"] = True
            f.upstream.initialize_model = fail
            with self.assertRaises(RuntimeError) as caught:
                invoke(f)
            self.assertIs(caught.exception, error)
            self.assertIs(f.upstream.get_action, f.original_action)
            self.assertIs(f.upstream.get_libero_env, f.original_env)
            self.assertIs(f.upstream.save_rollout_video, f.original_video)
            self.assertIs(f.openvla_utils.task_relevant_selection, f.original_selection)
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["evidence_valid"])
            self.assertEqual(status["raised_type"], "RuntimeError")

    def test_candidate_foreign_selection_is_preserved_and_invalidates_evidence(self):
        foreign = lambda *_args: (None, [1])

        def replace(f):
            f.openvla_utils.task_relevant_selection = foreign

        with georeuse_entry_fixture(modify_on_first_episode=replace) as (f, _):
            f.options["allow_georeuse"] = True
            self.assertEqual(invoke(f), 0)
            self.assertIs(f.openvla_utils.task_relevant_selection, foreign)
            self.assertIs(f.upstream.get_action, f.original_action)
            self.assertIs(f.upstream.get_libero_env, f.original_env)
            self.assertNotIn("predict_action", vars(f.candidate_model))
            self.assertEqual(f.counters["actions"], 8)
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["evidence_valid"])
            self.assertIn("Candidate hook ownership changed: task_relevant_selection", status["errors"])
            rows = [json.loads(line) for line in (f.root / "queries.jsonl").read_text().splitlines()]
            self.assertTrue(all(not row["timing_valid"] for row in rows if row["kind"] == "query"))

    def test_candidate_in_place_hook_change_remains_and_invalidates_evidence(self):
        changed = []
        foreign_link = object()

        def replace_link(f):
            hook = f.openvla_utils.task_relevant_selection
            hook.__wrapped__ = foreign_link
            changed.append(hook)

        with georeuse_entry_fixture(modify_on_first_episode=replace_link) as (f, _):
            f.options["allow_georeuse"] = True
            self.assertEqual(invoke(f), 0)
            self.assertIs(f.openvla_utils.task_relevant_selection, changed[0])
            self.assertIs(changed[0].__wrapped__, foreign_link)
            self.assertIs(f.upstream.get_action, f.original_action)
            self.assertNotIn("predict_action", vars(f.candidate_model))
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["evidence_valid"])
            self.assertIn("Candidate hook code/link changed: task_relevant_selection",
                          status["errors"])

    def test_candidate_settings_and_marker_must_match_before_hooks(self):
        for setting, value, error in (
            ("kv_transport_start_layer", 3, "Candidate KV start layer"),
            ("wrist_risk_max_reuse_rate", 0.0, "Candidate numeric setting"),
            ("vla_cache_geometry_trace", ROOT / "wrong.jsonl", "trace-off run-local marker"),
            ("vla_cache_geometry_timing_trace_detail", "summary", "trace-off run-local marker"),
        ):
            with self.subTest(setting=setting), georeuse_entry_fixture() as (f, _):
                f.options["allow_georeuse"] = True
                setattr(f.args, setting, value)
                with self.assertRaisesRegex(ValueError, error):
                    invoke(f)
                self.assertEqual(f.setup_counts["initialize"], 0)
                self.assertFalse(f.root.exists())

    def test_streaming_pin_failure_precedes_model_hooks_and_outputs(self):
        with entry_fixture() as f:
            error = OSError("streaming read failed")
            with mock.patch("analysis.stage1_baseline_input_audit.file_pin", side_effect=error):
                with self.assertRaises(OSError) as actual:
                    invoke(f)
            self.assertIs(actual.exception, error)
            self.assertEqual(f.setup_counts["initialize"], 0)
            self.assertIs(f.upstream.setup_logging, f.original_setup)
            self.assertFalse(f.root.exists())

    def test_default_disabled_does_no_inspection_files_or_hooks(self):
        result = object()
        stub = SimpleNamespace(main=lambda: result)
        self.assertIs(run_baseline_case(stub), result)

    def test_actual_subset_entry_and_pinned_task_ast_both_modes(self):
        for cache in (False, True):
            with self.subTest(cache=cache), entry_fixture(cache) as f:
                self.assertEqual(invoke(f), 0)
                status = json.loads((f.root / "entry-status.json").read_text())
                self.assertTrue(status["evaluation_completed"])
                self.assertTrue(status["evidence_valid"], status["errors"])
                self.assertFalse(status["stage1_exit_certified"])
                report = json.loads((f.root / "timing-report.json").read_text())
                self.assertEqual(report["episode_records"], 4)
                self.assertEqual(report["successes"], 2)
                self.assertEqual(report["warmed_queries"]["queries"], 3)
                self.assertEqual(f.setup_counts, {"initialize": 1, "log": 1, "runtime_read": 1})
                self.assertIs(f.upstream.setup_logging, f.original_setup)
                self.assertFalse(getattr(f.upstream.get_action, "_georeuse_baseline_timing", False))
                self.assertTrue(all(handle.closed for handle in f.handles))

    def test_original_rng_action_values_counters_and_args_unchanged(self):
        outcomes = []
        for enabled in (False, True):
            random.seed(703)
            with entry_fixture() as f:
                snapshot = vars(f.args).copy()
                if enabled:
                    result = invoke(f)
                else:
                    result = run_baseline_case(runner)
                outcomes.append(
                    (
                        result,
                        dict(f.counters),
                        [(r[0].values, r[1:]) for r in f.results],
                        random.getstate(),
                        f.rng.getstate(),
                    )
                )
                self.assertEqual(vars(f.args), snapshot)
        self.assertEqual(outcomes[0], outcomes[1])

    def test_original_exception_identity_and_failure_record_restoration(self):
        error = RuntimeError("original policy failure")
        with entry_fixture(action_error=error) as f:
            with self.assertRaises(RuntimeError) as actual:
                invoke(f)
            self.assertIs(actual.exception, error)
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["evidence_valid"])
            self.assertEqual(status["raised_type"], "RuntimeError")
            self.assertTrue(status["observer_status"]["closed"])
            self.assertIs(f.upstream.setup_logging, f.original_setup)

    def test_preflight_rejects_each_diagnostic_before_model_or_output(self):
        for name in (
            "cache_slot_trace",
            "frame_coherence_trace",
            "vla_cache_geometry_trace",
            "temporal_frame_trace",
        ):
            with self.subTest(name=name), entry_fixture() as f:
                setattr(f.args, name, f.parent / "trace.jsonl")
                with self.assertRaises(ValueError):
                    invoke(f)
                self.assertEqual(f.setup_counts["initialize"], 0)
                self.assertFalse(f.root.exists())

    def test_options_wrong_modes_trials_seed_and_protocol_reject(self):
        for name, value in (
            ("use_vla_cache", True),
            ("num_trials_per_task", 1),
            ("seed", 13),
            ("temporal_frame_protocol", "cache-epoch"),
            ("save_rollout_videos", True),
            ("load_in_8bit", True),
            ("run_id_note", "../../escape"),
        ):
            with self.subTest(name=name), entry_fixture() as f:
                setattr(f.args, name, value)
                with self.assertRaises(ValueError):
                    invoke(f)
                self.assertFalse(f.root.exists())

    def test_complete_checkpoint_content_pins_required(self):
        for mutate in (False, True):
            with self.subTest(mutate=mutate), entry_fixture() as f:
                if mutate:
                    (f.args.pretrained_checkpoint / "weights.bin").write_bytes(b"changed")
                else:
                    f.options["input_file_pins"].pop(
                        str(f.args.pretrained_checkpoint / "weights.bin")
                    )
                with self.assertRaises(ValueError):
                    invoke(f)
                self.assertEqual(f.setup_counts["initialize"], 0)

    def test_entry_source_pins_fail_before_hook_installation(self):
        with entry_fixture() as f:
            f.options["expected_entry_sources"] = {}
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertIs(f.upstream.setup_logging, f.original_setup)
            self.assertFalse(f.root.exists())

    def test_runtime_mismatch_stops_before_episode_and_records_failure(self):
        with entry_fixture() as f:
            f.options["expected_runtime_sources"] = function_pins(runner.main)
            with self.assertRaisesRegex(ValueError, "runtime pins changed"):
                invoke(f)
            self.assertEqual(f.counters["actions"], 0)
            self.assertFalse(
                json.loads((f.root / "entry-status.json").read_text())["evidence_valid"]
            )

    def test_query_source_mismatch_records_failure_and_closes_log(self):
        with entry_fixture() as f:
            f.options["expected_query_sources"] = function_pins(runner.main)
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertTrue(all(handle.closed for handle in f.handles))
            self.assertIs(f.upstream.setup_logging, f.original_setup)
            self.assertEqual(f.counters["actions"], 0)

    def test_unique_root_and_containment_never_overwrite(self):
        with entry_fixture() as f:
            f.root.mkdir()
            (f.root / "preserve.txt").write_text("existing")
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual((f.root / "preserve.txt").read_text(), "existing")
        with entry_fixture() as f:
            f.options["evidence_root"] = ROOT.parent / "outside-georeuse"
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.setup_counts["initialize"], 0)

    def test_missing_or_mutated_initial_state_file_pins_reject(self):
        for mutate in (False, True):
            with self.subTest(mutate=mutate), entry_fixture() as f:
                if mutate:
                    (f.parent / "initial-states.json").write_text("changed")
                else:
                    f.options["initial_state_files"] = {}
                with self.assertRaises(ValueError):
                    invoke(f)
                self.assertFalse(f.root.exists())

    def test_boolean_task_id_rejected_before_model_setup(self):
        with entry_fixture() as f:
            f.args.task_ids = [False, 1]
            with self.assertRaises(ValueError):
                invoke(f)
            self.assertEqual(f.setup_counts["initialize"], 0)

    def test_summary_seed_mismatch_invalidates_without_policy_repair(self):
        original = runner._jsonable

        def bad_config(config):
            result = original(config)
            if isinstance(result, dict) and "seed" in result:
                result["seed"] = 13
            return result

        with entry_fixture() as f, mock.patch.object(runner, "_jsonable", bad_config):
            self.assertEqual(invoke(f), 0)
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["evidence_valid"])
            self.assertTrue(any("seed mismatch" in error for error in status["errors"]))
            self.assertEqual(f.counters["actions"], 8)

    def test_synchronization_failure_keeps_actions_and_invalidates_trace(self):
        def failed_sync():
            raise RuntimeError("diagnostic sync failure")

        with entry_fixture() as f:
            f.options["synchronize"] = failed_sync
            self.assertEqual(invoke(f), 0)
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["evidence_valid"])
            self.assertFalse(status["observer_status"]["valid"])
            self.assertEqual(f.counters["actions"], 8)

    def test_foreign_deleted_setup_hook_is_not_restored(self):
        with entry_fixture() as f:
            original_log = f.upstream.log_message

            def changed_log(*args, **kwargs):
                if hasattr(f.upstream, "setup_logging"):
                    del f.upstream.setup_logging
                return original_log(*args, **kwargs)

            f.upstream.log_message = changed_log
            self.assertEqual(invoke(f), 0)
            self.assertFalse(hasattr(f.upstream, "setup_logging"))
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["evidence_valid"])
            self.assertIn("Entry setup-hook ownership changed", status["errors"])

    def test_persistence_failure_never_masks_original_policy_exception(self):
        from baselines.vla_cache import run_libero_baseline_timing as entry

        original_writer = entry.write_json

        def failed_status(path, value):
            if path.name == "entry-status.json":
                raise OSError("disk full")
            return original_writer(path, value)

        error = RuntimeError("policy exception must survive")
        with (
            entry_fixture(action_error=error) as f,
            mock.patch.object(entry, "write_json", failed_status),
        ):
            with self.assertRaises(RuntimeError) as actual:
                invoke(f)
            self.assertIs(actual.exception, error)
            self.assertFalse((f.root / "entry-status.json").exists())
            self.assertIs(f.upstream.setup_logging, f.original_setup)

    def test_persistence_failure_after_policy_success_is_fatal(self):
        from baselines.vla_cache import run_libero_baseline_timing as entry

        original_writer = entry.write_json

        def failed_status(path, value):
            if path.name == "entry-status.json":
                raise OSError("disk full")
            return original_writer(path, value)

        with (
            entry_fixture() as f,
            mock.patch.object(entry, "write_json", failed_status),
        ):
            with self.assertRaises(OSError):
                invoke(f)
            self.assertEqual(f.counters["actions"], 8)
            self.assertIs(f.upstream.setup_logging, f.original_setup)

    def test_post_model_log_path_mutation_stops_before_external_write(self):
        with entry_fixture() as f:
            original = f.upstream.initialize_model

            def changed_config(cfg):
                result = original(cfg)
                cfg.local_log_dir = str(f.parent / "not-evidence")
                return result

            f.upstream.initialize_model = changed_config
            with self.assertRaisesRegex(ValueError, "log path changed"):
                invoke(f)
            self.assertFalse((f.parent / "not-evidence").exists())
            self.assertEqual(f.setup_counts["log"], 0)
            self.assertIs(f.upstream.setup_logging, f.original_setup)

    def test_model_setup_exception_keeps_identity_and_independent_status(self):
        error = RuntimeError("model initialization failed")
        with entry_fixture() as f:

            def failed_model(cfg):
                raise error

            f.upstream.initialize_model = failed_model
            with self.assertRaises(RuntimeError) as actual:
                invoke(f)
            self.assertIs(actual.exception, error)
            status = json.loads((f.root / "entry-status.json").read_text())
            self.assertFalse(status["timing_installed"])
            self.assertFalse(status["evidence_valid"])
            self.assertIs(f.upstream.setup_logging, f.original_setup)


if __name__ == "__main__":
    unittest.main()
