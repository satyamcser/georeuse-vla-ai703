import contextlib
import functools
import hashlib
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from baselines.vla_cache import run_libero_full_policy_baseline as launcher


class LauncherTests(unittest.TestCase):
    def test_disabled_cli_never_reads_imports_or_launches(self):
        with patch.object(launcher, "execute", side_effect=AssertionError):
            self.assertEqual(launcher.main([]), 0)
            self.assertEqual(launcher.main(["--launch-book", "/absent"]), 0)

    def test_execute_requires_explicit_pin(self):
        with patch.object(launcher, "execute", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "pinned launch book"):
                launcher.main(["--execute"])

    def test_cutoff_rejects_before_book_or_project_io(self):
        with (
            patch.object(launcher.time, "time", return_value=launcher.LAUNCH_END),
            patch.object(launcher, "read_json", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "after cutoff"):
                launcher.execute({})

    def test_refused_pinned_book_preserves_negative_without_heavy_import(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "artifacts"
        ) as tmp:
            root = Path(tmp)
            book = {"job_root": str(root / "runs" / "refused"), "label": "cache"}
            with (
                patch.object(launcher, "ROOT", root),
                patch.object(launcher, "read_json", return_value=book),
                patch.object(launcher.time, "time", return_value=launcher.LAUNCH_END - 1),
                patch.object(launcher, "run_connected", side_effect=AssertionError),
            ):
                with self.assertRaisesRegex(ValueError, "launch book"):
                    launcher.execute({"path": "pinned-fixture", "sha256": "a" * 64})
                status = json.loads((root / "runs/refused/launcher-status.json").read_text())
                self.assertFalse(status["completed"])
                self.assertFalse(status["gpu_released"])
                self.assertEqual(status["raised_type"], "ValueError")
                with self.assertRaisesRegex(ValueError, "Unique"):
                    launcher.execute({})

    def test_streaming_pins_and_strict_json(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "artifacts"
        ) as tmp:
            root = Path(tmp)
            file = root / "record.json"
            with patch.object(launcher, "ROOT", root):
                for value, message in (('{"a":1,"a":2}', "Duplicate"), ('{"a":NaN}', "Nonfinite")):
                    file.write_text(value)
                    pin = {
                        "path": str(file),
                        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    }
                    with self.assertRaisesRegex(ValueError, message):
                        launcher.read_json(pin)
                file.write_text("{}")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    launcher.read_json({"path": str(file), "sha256": "a" * 64})
                link = root / "link"
                link.symlink_to(file)
                with self.assertRaisesRegex(ValueError, "Canonical"):
                    launcher.contained(str(link))
                with self.assertRaisesRegex(ValueError, "contained"):
                    launcher.contained(str(root.parent / "outside"))

    def readiness(self):
        now = launcher.LAUNCH_END - 1000
        book = {
            "schema": "georeuse-full-policy-launch-v1",
            "scope": "engineering-only",
            "evidence_valid": True,
            "declared_at_epoch": now - 10,
            "whole_job_upper_bound_seconds": 1000,
            "device": "cuda:0",
            "physical_index": 1,
            "physical_uuid": "GPU-fixture",
            "label": "full-inference",
            "proofs": {role: role for role in launcher.SCOPES},
            "preimport_sources": {str(Path(launcher.__file__).resolve()): "fake-only"},
            "module_files": {
                name: {"path": str(Path(launcher.__file__).resolve()), "sha256": "fake-only"}
                for name in launcher.MODULES
            },
            "runner_argv": [],
            "prepared": "prepared",
            "policy_options": "policy_options",
            "private_options": "private_options",
            "python_reference": {"sha256": "fixture-python"},
            "consumption_reference": {"sha256": "fixture-consumption"},
            "upstream_dir": str(launcher.ROOT / "third_party/fixture-upstream"),
            "import_paths": [str(launcher.ROOT / "third_party/fixture-upstream")],
        }
        book["prepared"] = {"sha256": "fixture-prepared"}
        book["proofs"]["protocol"] = {"sha256": "fixture-protocol"}
        records = {
            role: {
                "evidence_valid": True,
                "scope": scope,
                "failed_gates": [],
                "unknown_gates": [],
                "launch_book_declaration": now - 10,
            }
            for role, scope in launcher.SCOPES.items()
        }
        records["duration"].update(
            whole_job_upper_bound_seconds=1000,
            bound_basis="measured-phase-upper-bounds",
            phases={
                role: {"upper_bound_seconds": 100, "measurement": {"path": role}}
                for role in (
                    "preparation",
                    "pin_checks",
                    "setup",
                    "observation",
                    "workload",
                    "cleanup",
                    "mirror",
                )
            },
        )
        records["cpu_validation"].update(
            actual_runtime=True,
            remote_tests={"returncode": 0},
            ruff={"returncode": 0},
            format={"returncode": 0},
            launcher_sha256="fake-only",
        )
        cases = {
            "full-inference": {"label": "full-inference", "use_vla_cache": False},
            "cache": {"label": "cache", "use_vla_cache": True},
        }
        records["protocol"].update(physical_uuid="GPU-fixture", cases=cases)
        records["staging"]["prepared_sha256"] = "fixture-prepared"
        records["references"]["python_reference_sha256"] = "fixture-python"
        records["references"]["consumption_reference_sha256"] = "fixture-consumption"
        records["containment"]["import_paths"] = book["import_paths"]
        records["python_reference"] = {
            "schema": "source-declared-preinitialize-python-v1",
            "sources": dict(book["preimport_sources"]),
        }
        records.update(
            prepared={"valid": True},
            policy_options={},
            private_options={"case": cases["full-inference"]},
            consumption_reference={
                "schema": "georeuse-checkpoint-consumption-reference-v1",
                "loader_counts": {"model": {"/private/model": 1}},
                "installed_weights": {
                    role: {
                        "matched_entries": 1,
                        "bfloat16_bytes": 2,
                        "device": "cuda:0",
                    }
                    for role in ("model", "head", "proprio")
                },
            },
        )

        def read(pin):
            if type(pin) is str:
                return records[pin]
            if pin == book["prepared"]:
                return records["prepared"]
            if pin == book["proofs"]["protocol"]:
                return records["protocol"]
            if pin == book["python_reference"]:
                return records["python_reference"]
            if pin == book["consumption_reference"]:
                return records["consumption_reference"]
            return {
                "evidence_valid": True,
                "scope": "measured-duration-phase",
                "phase_name": pin["path"],
                "elapsed_seconds": 50,
            }

        return book, records, now, read

    def test_required_readiness_record_shapes_not_backend_validation(self):
        book, records, now, read = self.readiness()
        with (
            patch.object(launcher, "read_json", side_effect=read),
            patch.object(launcher, "checked_file"),
            patch.object(launcher, "digest", return_value="fake-only"),
        ):
            self.assertEqual(launcher.validate_readiness(book, now)["prepared"], {"valid": True})
            for role in launcher.SCOPES:
                with self.subTest(role=role):
                    records[role]["unknown_gates"] = ["required"]
                    with self.assertRaisesRegex(ValueError, "failed/unknown"):
                        launcher.validate_readiness(book, now)
                    records[role]["unknown_gates"] = []

    def test_python_reference_authority_and_preimport_sources_cannot_be_omitted(self):
        book, records, now, read = self.readiness()
        with (
            patch.object(launcher, "read_json", side_effect=read),
            patch.object(launcher, "checked_file"),
            patch.object(launcher, "digest", return_value="fake-only"),
        ):
            records["references"]["python_reference_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "not bound"):
                launcher.validate_readiness(book, now)
            records["references"]["python_reference_sha256"] = "fixture-python"
            records["python_reference"]["sources"] = {"/unknown-source.py": "absent"}
            with self.assertRaisesRegex(ValueError, "Python declaration sources"):
                launcher.validate_readiness(book, now)

    def test_consumption_reference_must_be_independently_hash_bound(self):
        book, records, now, read = self.readiness()
        with (
            patch.object(launcher, "read_json", side_effect=read),
            patch.object(launcher, "checked_file"),
            patch.object(launcher, "digest", return_value="fake-only"),
        ):
            records["references"]["consumption_reference_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "checkpoint-consumption book"):
                launcher.validate_readiness(book, now)
            records["references"]["consumption_reference_sha256"] = "fixture-consumption"
            records["consumption_reference"].pop("installed_weights")
            with self.assertRaisesRegex(ValueError, "checkpoint-consumption reference"):
                launcher.validate_readiness(book, now)

    def test_import_paths_require_independent_order_and_containment(self):
        book, records, now, read = self.readiness()
        with (
            patch.object(launcher, "read_json", side_effect=read),
            patch.object(launcher, "checked_file"),
            patch.object(launcher, "digest", return_value="fake-only"),
        ):
            records["containment"]["import_paths"] = []
            with self.assertRaisesRegex(ValueError, "search-path association"):
                launcher.validate_readiness(book, now)
            book["upstream_dir"] = "/outside-project"
            book["import_paths"] = ["/outside-project"]
            records["containment"]["import_paths"] = book["import_paths"]
            with self.assertRaisesRegex(ValueError, "contained"):
                launcher.validate_readiness(book, now)

    def test_only_concrete_owned_wrappers_can_change_python_exports(self):
        from georeuse.experiments.baseline_runtime_capture import (
            BaselineRuntimeCapture,
            initialization_source_pins,
        )

        def original(*args):
            return None

        upstream = SimpleNamespace(
            **dict.fromkeys(
                (
                    "initialize_model",
                    "get_action",
                    "run_task",
                    "run_episode",
                    "load_initial_states",
                ),
                original,
            )
        )
        modules = {
            "experiments.robot.libero.run_libero_eval": upstream,
            "transformers.modeling_utils": SimpleNamespace(load_state_dict=original),
            "experiments.robot.openvla_utils": SimpleNamespace(load_component_state_dict=original),
        }
        capture = BaselineRuntimeCapture(upstream, initialization_source_pins(upstream))
        try:
            self.assertEqual(
                launcher.owned_python_wrappers(modules, None, (original,)), (capture._wrapper,)
            )

            @functools.wraps(original)
            def foreign(*args):
                return original(*args)

            with patch.object(upstream, "get_action", foreign):
                with self.assertRaisesRegex(ValueError, "Unowned Python wrapper"):
                    launcher.owned_python_wrappers(modules, None, (original,))
            capture.valid = False
            with self.assertRaisesRegex(ValueError, "controller closed/invalid"):
                launcher.owned_python_wrappers(modules, None, (original,))
        finally:
            capture.close()

    def test_complete_duration_and_no_deadline_renewal(self):
        book, records, now, read = self.readiness()
        with (
            patch.object(launcher, "read_json", side_effect=read),
            patch.object(launcher, "checked_file"),
            patch.object(launcher, "digest", return_value="fake-only"),
        ):
            for moment in (launcher.LAUNCH_END, launcher.END + 1):
                with self.assertRaisesRegex(ValueError, "duration/window"):
                    launcher.validate_readiness(book, moment)
            book["whole_job_upper_bound_seconds"] = 3601
            with self.assertRaisesRegex(ValueError, "duration/window"):
                launcher.validate_readiness(book, now)
            book["whole_job_upper_bound_seconds"] = 1000
            records["duration"]["phases"].pop("observation")
            with self.assertRaisesRegex(ValueError, "measured duration phases"):
                launcher.validate_readiness(book, now)

    def test_cache_cannot_run_without_prior_release_association(self):
        book, records, now, read = self.readiness()
        book["label"] = "cache"
        book["previous_condition"] = "previous"
        records["private_options"]["case"] = records["protocol"]["cases"]["cache"]
        records["previous"] = {"evidence_valid": True, "gpu_released": False}
        with (
            patch.object(launcher, "read_json", side_effect=read),
            patch.object(launcher, "checked_file"),
            patch.object(launcher, "digest", return_value="fake-only"),
        ):
            with self.assertRaisesRegex(ValueError, "previous-condition"):
                launcher.validate_readiness(book, now)

    def inventory(self):
        now = 1234
        record = {
            "observed_at_epoch": now,
            "ssh_identity": "/home/satyam/.ssh/mlxp_satyam",
            "hosts": {host: {"read_only": True, "attempted": True} for host in launcher.HOSTS},
        }
        record["hosts"]["81"].update(
            hostname=socket.gethostname(),
            project_writable=True,
            cpu_cores=16,
            load1=2.0,
            omp_unset=True,
            gpu_uuid="GPU-fixture",
        )
        return (
            {"inventory": "fixture", "host_suffix": "81", "physical_uuid": "GPU-fixture"},
            record,
            now,
        )

    def test_inventory_all_seven_identity_freshness_and_cpu(self):
        book, record, now = self.inventory()
        with patch.object(launcher, "read_json", return_value=record):
            self.assertIs(launcher.validate_inventory(book, now), record)
            with self.assertRaisesRegex(ValueError, "Fresh"):
                launcher.validate_inventory(book, now + 121)
            record["hosts"]["66"] = {}
            with self.assertRaisesRegex(ValueError, "seven"):
                launcher.validate_inventory(book, now)
            record["hosts"].pop("66")
            record["hosts"]["81"]["load1"] = 13
            with self.assertRaisesRegex(ValueError, "CPU"):
                launcher.validate_inventory(book, now)

    def test_dynamic_source_cache_membership_and_content_fail_closed(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "artifacts"
        ) as tmp:
            root = Path(tmp)
            cache = root / "dynamic"
            cache.mkdir()
            file = cache / "model.py"
            file.write_text("# original fixture source\n")
            book = {
                "dynamic_cache_root": str(cache),
                "dynamic_cache_files": {str(file): hashlib.sha256(file.read_bytes()).hexdigest()},
            }
            with patch.object(launcher, "ROOT", root):
                launcher.dynamic_cache_guard(book)
                extra = cache / "unexpected.py"
                extra.write_text("# unplanned\n")
                with self.assertRaisesRegex(ValueError, "membership"):
                    launcher.dynamic_cache_guard(book)
                extra.unlink()
                file.write_text("# modified\n")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    launcher.dynamic_cache_guard(book)

    def test_no_preimport_containment_after_heavy_module_load(self):
        with patch.dict(sys.modules, {"torch": object()}):
            with self.assertRaisesRegex(ValueError, "before containment"):
                launcher.configure_environment(Path("/absent"), {})

    def test_environment_sets_actual_interpreter_and_tempfile_state_before_imports(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "artifacts"
        ) as tmp:
            root = Path(tmp)
            job, dynamic, upstream, config = (
                root / "job",
                root / "dynamic",
                root / "upstream",
                root / "libero/config.yaml",
            )
            for path in (job, dynamic, upstream, config.parent):
                path.mkdir()
            source = dynamic / "model.py"
            source.write_text("# independently prepared fixture\n")
            config.write_text("# pinned config fixture\n")
            book = {
                "physical_index": 1,
                "dynamic_cache_root": str(dynamic),
                "upstream_dir": str(upstream),
                "dynamic_cache_files": {
                    str(source): hashlib.sha256(source.read_bytes()).hexdigest()
                },
                "libero_config": {
                    "path": str(config),
                    "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                },
            }
            excluded = {
                "torch",
                "numpy",
                "transformers",
                "tokenizers",
                "libero",
                "robosuite",
                "matplotlib",
            }
            modules = {k: v for k, v in sys.modules.items() if k.split(".", 1)[0] not in excluded}
            with (
                patch.object(launcher, "ROOT", root),
                patch.dict(sys.modules, modules, clear=True),
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1"),
                patch.object(sys, "pycache_prefix", None),
                patch.object(sys, "dont_write_bytecode", False),
                patch.object(tempfile, "tempdir", None),
            ):
                launcher.configure_environment(job, book)
                self.assertEqual(sys.pycache_prefix, str(job / "cache/pycache"))
                self.assertTrue(sys.dont_write_bytecode)
                self.assertEqual(tempfile.tempdir, str(job / "tmp"))
                self.assertEqual(os.environ["HF_MODULES_CACHE"], str(dynamic))
                self.assertEqual(os.environ["LIBERO_CONFIG_PATH"], str(config.parent))

    def test_immediate_gpu_capacity_and_foreign_pid_guards(self):
        book = {"physical_index": 1, "physical_uuid": "GPU-fixture"}

        def run(command, **options):
            if any("query-gpu" in arg for arg in command):
                return SimpleNamespace(stdout="1, GPU-fixture, NVIDIA RTX 3090, 24000, 0\n")
            return SimpleNamespace(stdout=self.apps)

        self.apps = ""
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1", MUJOCO_EGL_DEVICE_ID="1"),
            patch.object(os, "getloadavg", return_value=(0, 0, 0)),
            patch.object(launcher.subprocess, "run", side_effect=run),
        ):
            self.assertEqual(launcher.device_guard(book)["free_mib"], 24000)
            self.apps = f"GPU-fixture, {os.getpid()}\n"
            with self.assertRaisesRegex(ValueError, "occupants"):
                launcher.device_guard(book)
            launcher.device_guard(book, allow_self=True)
            self.apps = "GPU-fixture, 999999999\n"
            with self.assertRaisesRegex(ValueError, "foreign"):
                launcher.device_guard(book, allow_self=True)
            book["physical_uuid"] = "GPU-different"
            with self.assertRaisesRegex(ValueError, "identity"):
                launcher.device_guard(book)

    def test_original_error_identity_and_owned_process_state_restored(self):
        from baselines.vla_cache import run_libero_private_baseline as private
        from georeuse.experiments import baseline_full_policy as policy
        from georeuse.experiments import baseline_python_reference as python
        from georeuse.experiments import contained_import_logging as logging
        from georeuse.experiments.baseline_checkpoint_calls import CheckpointCallCapture
        from georeuse.experiments.baseline_prismatic_runtime import CLASSES
        from georeuse.experiments.baseline_query_timing import BaselineQueryTiming
        from georeuse.experiments.baseline_runtime_capture import BaselineRuntimeCapture

        error = RuntimeError("original-identity")
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "artifacts"
        ) as tmp:
            root = Path(tmp)
            original_argv, original_path, cwd = sys.argv, list(sys.path), Path.cwd()
            file = root / "source.py"
            file.write_text("# fake wiring fixture\n")
            modules = {name: SimpleNamespace(__file__=str(file)) for name in launcher.MODULES}
            modules["tokenizers"].Tokenizer = object()
            modules["torch"].cuda = SimpleNamespace(synchronize=lambda: None)

            def original_initialize(*args):
                return None

            modules[
                "experiments.robot.libero.run_libero_eval"
            ].initialize_model = original_initialize
            modules["experiments.robot.libero.run_libero_eval"].get_action = lambda: None
            for name in ("run_task", "run_episode", "load_initial_states"):
                setattr(modules["experiments.robot.libero.run_libero_eval"], name, lambda: None)
            modules["transformers.modeling_utils"].load_state_dict = lambda: None
            modules["experiments.robot.openvla_utils"].load_component_state_dict = lambda: None
            args = SimpleNamespace(openvla_oft_dir=root / "upstream")
            (root / "upstream").mkdir()
            modules["baselines.vla_cache.run_libero_subset_eval"].parse_args = lambda: args
            witness = SimpleNamespace(read=lambda *args: {}, close=lambda: None, summary=lambda: {})
            python_witness = SimpleNamespace(
                generated_bindings=(),
                classes={
                    "owner_private_setup": private.PrivateSetup,
                    "owner_runtime_capture": BaselineRuntimeCapture,
                    "owner_checkpoint_calls": CheckpointCallCapture,
                    "owner_query_timing": BaselineQueryTiming,
                },
                endpoints={
                    "initialize": original_initialize,
                    "get_action": modules["experiments.robot.libero.run_libero_eval"].get_action,
                    **{
                        name: getattr(modules["experiments.robot.libero.run_libero_eval"], name)
                        for name in ("run_task", "run_episode", "load_initial_states")
                    },
                    "model_loader": modules["transformers.modeling_utils"].load_state_dict,
                    "component_loader": modules[
                        "experiments.robot.openvla_utils"
                    ].load_component_state_dict,
                    "owned_wrapper_reader": launcher.owned_python_wrappers,
                },
                close=lambda: None,
                summary=lambda: {},
            )
            book = {
                "upstream_dir": str(root / "upstream"),
                "import_paths": [str(root / "upstream")],
                "physical_uuid": "GPU-fixture",
                "module_files": {name: {"path": str(file)} for name in launcher.MODULES},
                "libero_config": {},
                "tokenizer_state": {},
                "runner_argv": [],
            }
            records = {
                "prepared": {},
                "policy_options": {},
                "python_reference": {
                    "classes": dict.fromkeys((*CLASSES, "cfg", *python_witness.classes))
                },
                "private_options": {
                    "loader_requirements": {"model": {}, "components": {}},
                    "expected_setup_sources": {},
                    "evidence_root": str(root / "condition"),
                },
                "consumption_reference": {
                    "schema": "georeuse-checkpoint-consumption-reference-v1",
                    "loader_counts": {},
                    "installed_weights": {},
                },
            }
            with (
                patch.object(launcher, "ROOT", root),
                patch.object(
                    launcher.importlib, "import_module", side_effect=lambda name: modules[name]
                ),
                patch.object(launcher, "checked_file", return_value=file),
                patch.object(launcher, "device_guard"),
                patch.object(launcher, "dynamic_cache_guard"),
                patch.object(
                    logging, "contained_robosuite_logging", return_value=contextlib.nullcontext()
                ),
                patch.object(logging, "validate_loaded_robosuite_logger"),
                patch.object(policy, "FullPolicyReader", return_value=witness),
                patch.object(python, "PythonReferenceWitness", return_value=python_witness),
                patch.object(private, "private_source_pins", return_value={}),
                patch.object(private, "run_private_baseline_case", side_effect=error),
            ):
                with self.assertRaises(RuntimeError) as caught:
                    launcher.run_connected(book, records, root)
            self.assertIs(caught.exception, error)
            self.assertIs(sys.argv, original_argv)
            self.assertEqual(sys.path, original_path)
            self.assertEqual(Path.cwd(), cwd)
            self.assertTrue((root / "policy-reader-status.json").is_file())
            self.assertIs(
                modules["experiments.robot.libero.run_libero_eval"].initialize_model,
                original_initialize,
            )


if __name__ == "__main__":
    unittest.main()
