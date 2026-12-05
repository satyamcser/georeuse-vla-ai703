import hashlib
import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from analysis import stage1_actual_policy_gpu_initialization_launch as launch
from analysis import stage1_actual_policy_gpu_initialization_reference as reference
from analysis import stage1_actual_policy_gpu_initialization_witness as witness
from analysis.stage1_actual_policy_cpu_initialization_witness import generated_bindings


class GpuInitializationReferenceTests(unittest.TestCase):
    def build(self, **changes):
        values = {
            "host": "143.248.201.80",
            "hostname": "gpu-host",
            "physical_gpu": 0,
            "gpu_uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef",
            "gpu_name": "NVIDIA GeForce RTX 3090",
            "minimum_free_mib": 23_000,
            "must_exit_by_utc": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        }
        values.update(changes)
        return reference.build(**values)

    def test_build_declares_one_gpu_initialization_and_no_inference(self):
        result = self.build()
        self.assertEqual(result["device"], "cuda:0")
        self.assertEqual(result["initialize_calls"], 1)
        self.assertEqual(result["get_action_calls"], 0)
        self.assertEqual(result["inference_calls"], 0)
        installed = result["consumption_reference"]["installed_weights"]
        self.assertEqual(
            {row["device"] for row in installed.values()},
            {"cuda:0"},
        )
        self.assertFalse(result["gpu_launch_authorized"])
        self.assertFalse(result["stage1_exit_certified"])
        self.assertTrue(result["private_copy_integrity"]["evidence_valid"])
        self.assertEqual(
            result["private_copy_integrity"]["checkpoint"],
            result["prepared"]["plan"]["checkpoint"],
        )
        self.assertEqual(result["libero_config"]["bytes"], 617)
        self.assertEqual(
            result["libero_config"]["sha256"],
            "7b8ce0e9a8a82948ffe6c25685dd3e06e31e21fadf237f78c2e526e87b1716bf",
        )

    def test_excluded_host_and_wrong_memory_threshold_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "nonexcluded"):
            self.build(host="143.248.201.66")
        with self.assertRaisesRegex(ValueError, "threshold"):
            self.build(minimum_free_mib=22_999)
        with self.assertRaisesRegex(ValueError, "threshold"):
            self.build(gpu_name="NVIDIA RTX A6000", minimum_free_mib=23_000)

    def test_explicit_fresh_inputs_are_exact_and_hash_pinned(self):
        explicit = dict(reference.DEFAULT_FRESH_INPUTS)
        result = self.build(fresh_inputs=explicit)
        self.assertEqual(
            result["input_pins"]["fresh_prepared"],
            explicit["prepared"][1],
        )
        missing = dict(explicit)
        missing.pop("integrity")
        with self.assertRaisesRegex(ValueError, "Exact fresh"):
            self.build(fresh_inputs=missing)
        changed = dict(explicit)
        path, digest = changed["prepared"]
        changed["prepared"] = (path, "0" * len(digest))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.build(fresh_inputs=changed)

    def test_v6_reference_moves_only_three_dynamic_source_paths(self):
        original_path = (
            reference.REPO
            / "analysis/stage1_actual_policy_gpu_initialization_reference_20261026T0001Z.json"
        )
        original = json.loads(original_path.read_bytes())
        root = Path("/rhome/satyam/projects/georeuse-vla/runs/witness-fixture")
        bound = reference.bind_run_cache_sources(original, root)
        for key, count in (("expected_sources", 54), ("runtime_sources", 41)):
            self.assertEqual(len(bound[key]), count)
            before = set(original[key])
            after = set(bound[key])
            self.assertEqual(len(before - after), 3)
            self.assertEqual(len(after - before), 3)
            self.assertEqual(sorted(original[key].values()), sorted(bound[key].values()))
            self.assertTrue(all(Path(path).is_relative_to(root) for path in after - before))
        with self.assertRaisesRegex(ValueError, "Exact archived dynamic module"):
            reference.bind_run_cache_sources(bound, root)

    def test_run_bound_declaration_uses_corrected_source_counts(self):
        root = Path("/rhome/satyam/projects/georeuse-vla/runs/witness-fixture")
        with self.assertRaisesRegex(ValueError, "Explicit fresh checkpoint inputs"):
            self.build(run_root=root)
        fixture = dict(reference.DEFAULT_FRESH_INPUTS)
        result = self.build(run_root=root, fresh_inputs=fixture)
        self.assertEqual(result["run_root"], str(root))
        self.assertEqual(len(result["expected_sources"]), 54)
        self.assertEqual(len(result["runtime_sources"]), 41)
        path = str(reference.REMOTE_REPO / reference.LAYOUT_SOURCE)
        self.assertEqual(
            result["expected_setup_sources"][path],
            reference.sha256(reference.REPO / reference.LAYOUT_SOURCE),
        )


class GpuInitializationLaunchTests(unittest.TestCase):
    def test_witness_requires_uuid_instead_of_gpu_ordinal(self):
        declared = {
            "selected_gpu_uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef",
            "selected_physical_gpu": 3,
            "libero_config": {"path": "/rhome/satyam/projects/georeuse-vla/.libero/config.yaml"},
        }
        run_root = Path("/rhome/satyam/projects/georeuse-vla/runs/witness-fixture")
        env = launch.contained_environment(declared, run_root)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], declared["selected_gpu_uuid"])
        for name in launch.CACHE_DIRECTORIES:
            self.assertTrue(Path(env[name]).is_relative_to(run_root))
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}):
            with self.assertRaisesRegex(ValueError, "predeclared physical GPU"):
                witness.require_environment(declared, run_root)
        with mock.patch.dict(os.environ, {**env, "HF_MODULES_CACHE": "/shared/modules"}):
            with self.assertRaisesRegex(ValueError, "Exact run-local path"):
                witness.require_environment(declared, run_root)

    def test_run_local_cache_seeds_only_predeclared_bytes(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=workspace / "analysis") as directory:
            root = Path(directory)
            run_root = root / "run"
            checkpoint = root / "private"
            checkpoint.mkdir()
            declared = {
                "checkpoint": str(checkpoint),
                "selected_gpu_uuid": "GPU-test",
                "prepared": {"copied": {}},
                "runtime_sources": {},
                "expected_sources": {},
            }

            def write_pin(path, payload):
                path.write_bytes(payload)
                return {
                    "path": str(path),
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }

            env = launch.contained_environment(declared, run_root)
            package = Path(env["HF_MODULES_CACHE"]) / "transformers_modules/private"
            for name in launch.MODEL_MODULES:
                pin = write_pin(checkpoint / name, name.encode())
                declared["prepared"]["copied"][name] = pin
                declared["runtime_sources"][str(package / name)] = pin["sha256"]
            declared["expected_sources"] = dict(declared["runtime_sources"])
            declared["libero_config"] = write_pin(root / "config.yaml", b"fixture")

            with mock.patch.object(launch, "ROOT", root):
                bad = {**declared, "expected_sources": {}}
                with self.assertRaisesRegex(ValueError, "Exact run-local dynamic source pins"):
                    launch.seed_run_environment(bad, run_root, env)
                self.assertFalse(run_root.exists())
                launch.seed_run_environment(declared, run_root, env)

            for name in launch.MODEL_MODULES:
                self.assertEqual((package / name).read_bytes(), name.encode())
            self.assertEqual((package / "__init__.py").read_bytes(), b"")
            self.assertEqual(
                (Path(env["LIBERO_CONFIG_PATH"]) / "config.yaml").read_bytes(), b"fixture"
            )

    def test_require_idle_uses_physical_uuid_and_exact_empty_pid_set(self):
        declared = {
            "selected_physical_gpu": 3,
            "selected_gpu_uuid": "GPU-test",
            "selected_gpu_name": "NVIDIA GeForce RTX 3090",
            "required_prelaunch_compute_pids": [],
            "maximum_utilization_percent": 5,
            "minimum_free_mib": 23_000,
        }
        row = {
            "index": 3,
            "uuid": "GPU-test",
            "name": "NVIDIA GeForce RTX 3090",
            "total_mib": 24_576,
            "free_mib": 24_100,
            "utilization_percent": 0,
        }
        with (
            mock.patch.object(launch, "gpu_inventory", return_value=[row]),
            mock.patch.object(launch, "compute_processes", return_value=[]),
        ):
            self.assertEqual(launch.require_idle(declared)["compute_pids"], [])
        with (
            mock.patch.object(launch, "gpu_inventory", return_value=[row]),
            mock.patch.object(launch, "compute_processes", return_value=[991]),
            self.assertRaisesRegex(ValueError, "occupants"),
        ):
            launch.require_idle(declared)


class DynamicClassObserverTests(unittest.TestCase):
    def test_observer_preserves_return_and_error_identity_and_restores(self):
        loaded = ModuleType("fixture_dynamic_module")
        loaded.__file__ = __file__

        class Loaded:
            pass

        Loaded.__module__ = loaded.__name__
        loaded.Loaded = Loaded
        sys.modules[loaded.__name__] = loaded
        endpoint = ModuleType("fixture_loader")
        endpoint.__file__ = __file__
        expected_error = RuntimeError("original")

        def original(class_name, module_path, *, force_reload=False):
            if class_name == "fail":
                raise expected_error
            return Loaded

        endpoint.get_class_in_module = original
        try:
            with mock.patch.object(witness, "sha256", return_value=witness.DYNAMIC_LOADER_SHA256):
                saved, observer, events, _ = witness.install_dynamic_class_observer(endpoint)
            self.assertIs(saved, original)
            self.assertIs(endpoint.get_class_in_module, observer)
            self.assertIs(observer("Loaded", "module.py"), Loaded)
            with self.assertRaises(RuntimeError) as caught:
                observer("fail", "module.py")
            self.assertIs(caught.exception, expected_error)
            self.assertEqual([event["completed"] for event in events], [True, False])
            endpoint.get_class_in_module = saved
            self.assertIs(endpoint.get_class_in_module, original)
        finally:
            sys.modules.pop(loaded.__name__, None)


class GeneratedConfigBindingTests(unittest.TestCase):
    def test_dataclass_repr_binds_generated_wrapped_function(self):
        @dataclass
        class Config:
            value: int = 7

        sources = ["/pinned/config.py", "/pinned/dataclasses.py"]
        manifest = {
            "sources": {path: {"sha256": str(index) * 64} for index, path in enumerate(sources, 1)},
            "classes": {
                "experiments.robot.libero.run_libero_eval.GenerateConfig": {
                    "methods": {
                        name: {"generated_sources": sources}
                        for name in ("__init__", "__repr__", "__eq__")
                    }
                }
            },
        }
        records = generated_bindings(SimpleNamespace(GenerateConfig=Config), manifest)
        exposed_repr = vars(Config)["__repr__"]
        self.assertEqual(len(records), 3)
        self.assertIs(records[1][0], exposed_repr.__wrapped__)
        self.assertIsNot(records[1][0], exposed_repr)
        self.assertTrue(all(record[0].__code__.co_filename == "<string>" for record in records))


if __name__ == "__main__":
    unittest.main()
