import ast
import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from analysis.stage1_baseline_input_audit import file_pin, tree_pins
from georeuse.experiments.baseline_checkpoint_layout import (
    checkpoint_plan,
    materialize_checkpoint,
    setup_effect_report,
)

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent if REPO.name == "repo" else REPO
UPSTREAM = "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
SOURCE_SHA = "0ee61ce0eb79f9a661ec4a99454878d8842cc0d6d62fb00c4b2ba5de4573631c"


@contextlib.contextmanager
def fixture():
    with tempfile.TemporaryDirectory(dir=REPO / "analysis") as directory:
        parent = Path(directory)
        source = parent / "original" / "checkpoint"
        source.mkdir(parents=True)
        (source / "config.json").write_text('{"auto_map": {"old": "old"}, "untouched": 9}')
        (source / "modeling_prismatic.py").write_bytes(b"OLD FAKE MODEL CODE")
        (source / "configuration_prismatic.py").write_bytes(b"SAME FAKE CONFIG CODE")
        (source / "weights.safetensors").write_bytes(b"FAKE DATA, NO MODEL")
        (source / "nested").mkdir()
        (source / "nested/statistics.json").write_bytes(b"{}")
        (source / ".cache").mkdir()
        (source / ".cache/metadata").write_bytes(b"HISTORICAL CACHE")
        (source / "config.json.back.historical").write_bytes(b"HISTORICAL BACKUP")
        logic = parent / "prismatic"
        logic.mkdir()
        (logic / "modeling_prismatic.py").write_bytes(b"NEW FAKE MODEL CODE")
        (logic / "configuration_prismatic.py").write_bytes(b"SAME FAKE CONFIG CODE")
        manifest = tree_pins(source, ROOT)
        plan = checkpoint_plan(source, manifest, parent / "staged", ROOT)
        pins = {
            name: file_pin(logic / name, ROOT)
            for name in ("modeling_prismatic.py", "configuration_prismatic.py")
        }
        yield parent, plan, pins


def actual_loader_function(name, extra=None):
    base = (
        ROOT
        if REPO.name == "repo"
        else REPO / "artifacts/remote/decoder_capture_loaded_sources_20261010"
    )
    source = base / UPSTREAM / "experiments/robot/openvla_utils.py"
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Actual loader source changed")
    node = next(
        node
        for node in ast.parse(raw).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    namespace = {
        "os": os,
        "shutil": shutil,
        "json": json,
        "datetime": SimpleNamespace(
            now=lambda: SimpleNamespace(strftime=lambda value: "20261010_222300")
        ),
    }
    namespace.update(extra or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)  # noqa: S102
    return namespace[name]


def run_fake_setup(prepared, pins):
    checkpoint = prepared["plan"]["checkpoint"]
    update = actual_loader_function("update_auto_map")
    sync = actual_loader_function(
        "_handle_file_sync",
        {"check_identical_files": lambda a, b: Path(a).read_bytes() == Path(b).read_bytes()},
    )
    sync_walk = actual_loader_function("check_model_logic_mismatch", {"_handle_file_sync": sync})
    original_cwd = Path.cwd()
    with contextlib.redirect_stdout(io.StringIO()):
        update(checkpoint)
        try:
            os.chdir(Path(pins["modeling_prismatic.py"]["path"]).parent.parent)
            sync_walk(checkpoint)
        finally:
            os.chdir(original_cwd)


class CheckpointLayoutTests(unittest.TestCase):
    def test_disabled_no_inspection_or_writes(self):
        with mock.patch(
            "georeuse.experiments.baseline_checkpoint_layout.checkpoint_plan",
            side_effect=AssertionError,
        ):
            self.assertIsNone(materialize_checkpoint(object()))
            self.assertIsNone(setup_effect_report(object(), object()))

    def test_nonboolean_optin_rejects_before_inspection(self):
        for enabled in (None, 0, 1, "True"):
            with self.subTest(enabled=enabled), self.assertRaises(ValueError):
                materialize_checkpoint(object(), enabled=enabled)
            with self.subTest(enabled=enabled), self.assertRaises(ValueError):
                setup_effect_report(object(), object(), enabled=enabled)

    def test_plan_no_writes_explicit_omissions(self):
        with fixture() as (parent, plan, _):
            self.assertFalse((parent / "staged").exists())
            self.assertEqual(len(plan["active_files"]), 5)
            self.assertEqual(len(plan["omitted_files"]), 2)
            self.assertFalse(plan["launch_ready"])
            self.assertFalse(plan["actual_model_loader_validated"])

    def test_independent_copies_original_untouched(self):
        with fixture() as (_, plan, _):
            before = tree_pins(plan["source"], ROOT)
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            self.assertTrue(prepared["valid"])
            self.assertEqual(tree_pins(plan["source"], ROOT), before)
            for name, pin in prepared["copied"].items():
                original = Path(plan["active_files"][name]["path"])
                target = Path(pin["path"])
                self.assertEqual(original.read_bytes(), target.read_bytes())
                self.assertNotEqual(original.stat().st_ino, target.stat().st_ino)
                self.assertFalse(target.is_symlink())
            self.assertFalse((Path(plan["checkpoint"]) / ".cache").exists())

    def test_actual_loader_writes_only_fake_private_copy(self):
        with fixture() as (_, plan, pins):
            before = tree_pins(plan["source"], ROOT)
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            report = setup_effect_report(prepared, pins, enabled=True)
            self.assertTrue(report["valid"])
            self.assertEqual(len(report["setup_backup_pins"]), 2)
            self.assertEqual(tree_pins(plan["source"], ROOT), before)
            self.assertFalse(report["launch_ready"])
            self.assertFalse(report["actual_model_loader_validated"])

    def test_config_already_canonical_still_requires_backup(self):
        with fixture() as (_, plan, pins):
            source = Path(plan["source"])
            config = {
                "auto_map": {
                    "AutoConfig": "configuration_prismatic.OpenVLAConfig",
                    "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction",
                }
            }
            (source / "config.json").write_text(json.dumps(config, indent=2))
            (source / "modeling_prismatic.py").write_bytes(
                Path(pins["modeling_prismatic.py"]["path"]).read_bytes()
            )
            plan = checkpoint_plan(source, tree_pins(source, ROOT), plan["staging_root"], ROOT)
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            original_cwd = Path.cwd()
            run_fake_setup(prepared, pins)
            self.assertEqual(Path.cwd(), original_cwd)
            report = setup_effect_report(prepared, pins, enabled=True)
            self.assertEqual(len(report["setup_backup_pins"]), 1)
            self.assertEqual(
                report["prepared_file_pins"]["config.json"]["sha256"],
                prepared["copied"]["config.json"]["sha256"],
            )

    def test_budget_missing_bool_or_small(self):
        with fixture() as (parent, plan, _):
            for budget in (None, True, 1, -1):
                with self.subTest(budget=budget), self.assertRaises(ValueError):
                    materialize_checkpoint(plan, enabled=True, max_copy_bytes=budget)
            self.assertFalse((parent / "staged").exists())

    def test_existing_root_never_overwritten(self):
        with fixture() as (parent, plan, _):
            (parent / "staged").mkdir()
            (parent / "staged/user-file").write_bytes(b"user")
            with self.assertRaises(ValueError):
                materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            self.assertEqual((parent / "staged/user-file").read_bytes(), b"user")

    def test_tampered_plan_rejects(self):
        with fixture() as (parent, plan, _):
            plan["copy_bytes"] = 0
            with self.assertRaises(ValueError):
                materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            self.assertFalse((parent / "staged").exists())

    def test_source_changed_before_prepare(self):
        with fixture() as (parent, plan, _):
            (Path(plan["source"]) / "weights.safetensors").write_bytes(b"MUTATED")
            with self.assertRaises(ValueError):
                materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            self.assertFalse((parent / "staged").exists())

    def test_source_membership_changed(self):
        with fixture() as (parent, plan, _):
            (Path(plan["source"]) / "unexpected").write_bytes(b"extra")
            with self.assertRaises(ValueError):
                materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            self.assertFalse((parent / "staged").exists())

    def test_source_symlink_rejects(self):
        with fixture() as (parent, plan, _):
            (Path(plan["source"]) / "alias").symlink_to(Path(plan["source"]) / "config.json")
            with self.assertRaises(ValueError):
                materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            self.assertFalse((parent / "staged").exists())

    def test_nested_or_parent_staging_rejects(self):
        with fixture() as (_, plan, _):
            for stage in (
                plan["source"],
                str(Path(plan["source"]) / "child"),
                str(Path(plan["source"]).parent),
            ):
                with self.subTest(stage=stage), self.assertRaises(ValueError):
                    checkpoint_plan(plan["source"], plan["source_files"], stage, ROOT)

    def test_invalid_names_and_pins(self):
        with fixture() as (_, plan, _):
            for name in ("../outside", "/absolute", "a//b", "./config.json", 7):
                files = copy.deepcopy(plan["source_files"])
                files[name] = files.pop("config.json")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    checkpoint_plan(plan["source"], files, plan["staging_root"], ROOT)
            files = copy.deepcopy(plan["source_files"])
            files["config.json"]["bytes"] = True
            with self.assertRaises(ValueError):
                checkpoint_plan(plan["source"], files, plan["staging_root"], ROOT)

    def test_unrecognized_backup_rejects_no_discovery_repair(self):
        with fixture() as (_, plan, _):
            path = Path(plan["source"]) / "action_head_checkpoint.pt.back.unknown"
            path.write_bytes(b"unknown")
            files = tree_pins(plan["source"], ROOT)
            with self.assertRaises(ValueError):
                checkpoint_plan(plan["source"], files, plan["staging_root"], ROOT)

    def test_partial_copy_failure_retained(self):
        with fixture() as (parent, plan, _):
            real_open = Path.open

            def failing_open(path, *args, **kwargs):
                if path == Path(plan["checkpoint"]) / "weights.safetensors" and args == ("xb",):
                    raise OSError("FAKE disk failure")
                return real_open(path, *args, **kwargs)

            with mock.patch.object(Path, "open", failing_open), self.assertRaises(OSError):
                materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            status = json.loads((parent / "staged/preparation-status.json").read_text())
            self.assertFalse(status["valid"])
            self.assertTrue(status["partial_data_preserved"])
            self.assertTrue((parent / "staged/preparation-intent.json").exists())

    def test_growing_source_does_not_overwrite_copy_budget(self):
        with fixture() as (_, plan, _):
            real_open = Path.open
            original = Path(plan["source"]) / "weights.safetensors"

            def growing_open(path, *args, **kwargs):
                if path == original and args == ("rb",) and Path(plan["checkpoint"]).exists():
                    with real_open(original, "wb") as sink:
                        sink.write(b"GREW" * 1024)
                return real_open(path, *args, **kwargs)

            with mock.patch.object(Path, "open", growing_open), self.assertRaises(ValueError):
                materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            self.assertEqual((Path(plan["checkpoint"]) / "weights.safetensors").read_bytes(), b"")

    def test_without_actual_setup_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_unexpected_weight_mutation_rejects_no_repair(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            weights = Path(plan["checkpoint"]) / "weights.safetensors"
            weights.write_bytes(b"BAD FAKE WEIGHTS")
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)
            self.assertEqual(weights.read_bytes(), b"BAD FAKE WEIGHTS")

    def test_forged_copy_record_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            prepared["copied"]["weights.safetensors"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_unexpected_addition_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            (Path(plan["checkpoint"]) / "extra").write_bytes(b"extra")
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_backup_content_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            (Path(plan["checkpoint"]) / "config.json.back.20261010_222300").write_bytes(
                b"wrong backup"
            )
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_backup_hardlink_to_original_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            backup = Path(plan["checkpoint"]) / "config.json.back.20261010_222300"
            original = Path(plan["source"]) / "config.json"
            backup.unlink()
            os.link(original, backup)
            with self.assertRaisesRegex(ValueError, "Setup backup acquired a shared storage inode"):
                setup_effect_report(prepared, pins, enabled=True)
            self.assertEqual(backup.stat().st_ino, original.stat().st_ino)

    def test_original_mutation_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            (Path(plan["source"]) / "weights.safetensors").write_bytes(b"original changed")
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_logic_source_mutation_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            Path(pins["modeling_prismatic.py"]["path"]).write_bytes(b"changed actual code")
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_model_role_cannot_substitute_checkpoint_copy(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            pins["modeling_prismatic.py"] = file_pin(
                Path(plan["checkpoint"]) / "modeling_prismatic.py", ROOT
            )
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_prepared_symlink_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            path = Path(plan["checkpoint"]) / "weights.safetensors"
            path.unlink()
            path.symlink_to(Path(plan["source"]) / "weights.safetensors")
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_prepared_hardlink_rejects(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            path = Path(plan["checkpoint"]) / "weights.safetensors"
            path.unlink()
            os.link(Path(plan["source"]) / "weights.safetensors", path)
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)

    def test_extra_config_backups_reject(self):
        with fixture() as (_, plan, pins):
            prepared = materialize_checkpoint(plan, enabled=True, max_copy_bytes=1024)
            run_fake_setup(prepared, pins)
            checkpoint = Path(plan["checkpoint"])
            shutil.copyfile(
                checkpoint / "config.json.back.20261010_222300",
                checkpoint / "config.json.back.20261010_222301",
            )
            with self.assertRaises(ValueError):
                setup_effect_report(prepared, pins, enabled=True)


if __name__ == "__main__":
    unittest.main()
