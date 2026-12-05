import ast
import contextlib
import hashlib
import io
import json
import os
import pickle
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from analysis.stage1_baseline_input_audit import (
    array_states,
    audit,
    contained,
    file_pin,
    literal_assignment,
    state_pins,
    task_names,
    tree_pins,
)

ROOT = Path(__file__).resolve().parents[1]


def archive(states, *, trailing=b"", extra=None):
    sink = io.BytesIO()
    with zipfile.ZipFile(sink, "w") as output:
        output.writestr("archive/data.pkl", pickle.dumps(states, protocol=2) + trailing)
        output.writestr("archive/version", "3\n")
        if extra is not None:
            output.writestr("archive/extra", extra)
    return sink.getvalue()


class InputAuditTests(unittest.TestCase):
    def loader_function(self, name, extra=None):
        source_root = (
            ROOT.parent
            if ROOT.name == "repo"
            else ROOT / "artifacts/remote/decoder_capture_loaded_sources_20261010"
        )
        source = (
            source_root
            / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b"
            / "src/openvla-oft/experiments/robot/openvla_utils.py"
        )
        raw = source.read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "0ee61ce0eb79f9a661ec4a99454878d8842cc0d6d62fb00c4b2ba5de4573631c",
        )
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
                now=lambda: SimpleNamespace(strftime=lambda value: "FAKE_CPU_TIMESTAMP")
            ),
        }
        namespace.update(extra or {})
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)  # noqa: S102
        return namespace[name]

    def test_pinned_loader_rewrites_fake_config_and_adds_backup(self):
        update = self.loader_function("update_auto_map")
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            config = Path(directory) / "config.json"
            original = b'{"auto_map": {"old": "old"}, "unchanged": 7}\n'
            config.write_bytes(original)
            with contextlib.redirect_stdout(io.StringIO()):
                update(directory)
            self.assertEqual(
                (Path(directory) / "config.json.back.FAKE_CPU_TIMESTAMP").read_bytes(), original
            )
            value = json.loads(config.read_bytes())
            self.assertEqual(value["unchanged"], 7)
            self.assertEqual(
                value["auto_map"],
                {
                    "AutoConfig": "configuration_prismatic.OpenVLAConfig",
                    "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction",
                },
            )
            self.assertNotEqual(config.read_bytes(), original)

    def test_pinned_loader_identical_source_no_write(self):
        sync = self.loader_function(
            "_handle_file_sync",
            {"check_identical_files": lambda a, b: Path(a).read_bytes() == Path(b).read_bytes()},
        )
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            current, target = (Path(directory) / name for name in ("current.py", "checkpoint.py"))
            current.write_bytes(b"same")
            target.write_bytes(b"same")
            before = target.stat()
            with contextlib.redirect_stdout(io.StringIO()):
                sync(str(current), str(target), "FAKE")
            self.assertEqual(target.stat().st_mtime_ns, before.st_mtime_ns)
            self.assertEqual(len(list(Path(directory).iterdir())), 2)

    def test_pinned_loader_mismatch_copies_and_preserves_backup(self):
        sync = self.loader_function(
            "_handle_file_sync",
            {"check_identical_files": lambda a, b: Path(a).read_bytes() == Path(b).read_bytes()},
        )
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            current, target = (Path(directory) / name for name in ("current.py", "checkpoint.py"))
            current.write_bytes(b"NEW FAKE SOURCE")
            target.write_bytes(b"OLD FAKE SOURCE")
            with contextlib.redirect_stdout(io.StringIO()):
                sync(str(current), str(target), "FAKE")
            self.assertEqual(target.read_bytes(), current.read_bytes())
            self.assertEqual(
                Path(str(target) + ".back.FAKE_CPU_TIMESTAMP").read_bytes(), b"OLD FAKE SOURCE"
            )

    def test_hash_and_no_modification(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            path = root / "weights"
            path.write_bytes(b"FAKE checkpoint, not model weights")
            before = path.stat()
            pin = file_pin(path, root)
            self.assertEqual(pin["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(before.st_mtime_ns, path.stat().st_mtime_ns)
            self.assertEqual(pin["bytes"], len(path.read_bytes()))

    def test_stream_larger_than_chunk(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            path = root / "weights"
            data = b"0" * (8 * 1024 * 1024 + 7)
            path.write_bytes(data)
            self.assertEqual(file_pin(path, root)["sha256"], hashlib.sha256(data).hexdigest())

    def test_changed_file_rejects(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            path = root / "weights"
            path.write_bytes(b"first")
            real_open = Path.open

            def changed_open(value, *args, **kwargs):
                if value == path:
                    with real_open(path, "wb") as sink:
                        sink.write(b"longer changed bytes")
                return real_open(value, *args, **kwargs)

            with mock.patch.object(Path, "open", changed_open), self.assertRaises(ValueError):
                file_pin(path, root)

    def test_outside_root_and_root_itself_reject(self):
        for path in (ROOT, ROOT.parent / "outside"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                contained(path, ROOT)

    def test_external_symlink_rejects(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            (root / "escape").symlink_to(ROOT / "context.md")
            with self.assertRaises(ValueError):
                file_pin(root / "escape", root)

    def test_aliases_reject(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            child = root / "child"
            child.mkdir()
            (child / "original").write_bytes(b"one")
            (child / "alias").symlink_to(child / "original")
            with self.assertRaises(ValueError):
                tree_pins(child, root)

    def test_empty_tree_rejects(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            child = root / "child"
            child.mkdir()
            with self.assertRaises(ValueError):
                tree_pins(child, root)

    def test_literal_source_no_execution(self):
        self.assertEqual(literal_assignment("x = [1, 2]\nraise RuntimeError()", "x"), [1, 2])
        for source in ("x = dangerous()", "x=1\nx=2", "y=3"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                literal_assignment(source, "x")

    def test_task_order(self):
        names = [f"task_{index}" for index in range(10)]
        mapping = f"libero_task_map = {{'libero_spatial': {names!r}}}"
        orders = f"task_orders = {[list(range(10))]!r}"
        self.assertEqual(task_names(mapping, orders), names)
        with self.assertRaises(ValueError):
            task_names(mapping, "task_orders = [[9,8,7,6,5,4,3,2,1,0]]")

    def test_array_exact_and_untouched(self):
        states = np.arange(50 * 20, dtype=np.float64).reshape(50, 20)
        raw = archive(states)
        decoded = array_states(raw)
        self.assertEqual(decoded.dtype, states.dtype)
        self.assertEqual(decoded.tobytes(), states.tobytes())
        self.assertEqual(raw, archive(states))

    def test_invalid_matrices(self):
        for states in (
            np.arange(20),
            np.zeros((4, 2)),
            np.zeros((5, 0)),
            np.ones((5, 2), dtype=np.int64),
            np.full((5, 2), np.nan),
            np.full((5, 2), "text", dtype=object),
        ):
            with (
                self.subTest(shape=states.shape, dtype=states.dtype),
                self.assertRaises(ValueError),
            ):
                array_states(archive(states))

    def test_forbidden_global_not_called(self):
        with self.assertRaises(ValueError):
            array_states(archive(Path("/does-not-exist")))

    def test_archive_rejections(self):
        states = np.zeros((5, 2))
        for raw in (archive(states, trailing=b"trailing"), archive(states, extra=b"extra")):
            with self.subTest(length=len(raw)), self.assertRaises(ValueError):
                array_states(raw)

    def test_oversized_budget(self):
        with self.assertRaises(ValueError):
            array_states(b"0" * (2 * 1024 * 1024 + 1))

    def test_five_vector_fingerprints(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            path = root / "states"
            states = np.arange(100, dtype=np.float64).reshape(10, 10)
            path.write_bytes(archive(states))
            pins = state_pins(path, root)
            self.assertEqual(pins["available_shape"], [10, 10])
            self.assertEqual(pins["selected_indices"], list(range(5)))
            self.assertEqual(
                pins["selected_vectors"][2]["sha256"],
                hashlib.sha256(states[2].tobytes()).hexdigest(),
            )

    def test_duplicate_vectors_reject(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            path = root / "states"
            path.write_bytes(archive(np.zeros((50, 10))))
            with self.assertRaises(ValueError):
                state_pins(path, root)

    def test_complete_fake_input_audit(self):
        import yaml

        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as directory:
            root = Path(directory)
            checkpoint, libero, upstream = (
                root / name for name in ("checkpoint", "libero", "upstream")
            )
            checkpoint.mkdir()
            (checkpoint / "fake-weights").write_bytes(b"NO MODEL")
            (libero / "benchmark").mkdir(parents=True)
            (libero / "__init__.py").write_text("raise RuntimeError('must not import')")
            names = [f"task_{index}" for index in range(10)]
            (libero / "benchmark/libero_suite_task_map.py").write_text(
                f"libero_task_map = {{'libero_spatial': {names!r}}}"
            )
            (libero / "benchmark/__init__.py").write_text(
                f"task_orders = {[list(range(10))]!r}\nraise RuntimeError('must not import')"
            )
            (upstream / "experiments/robot/libero").mkdir(parents=True)
            (upstream / "experiments/robot/libero/run_libero_eval.py").write_text(
                "# fake CPU fixture"
            )
            (upstream / "experiments/robot/openvla_utils.py").write_text("# fake CPU fixture")
            for child in ("init_files", "bddl_files"):
                (libero / child / "libero_spatial").mkdir(parents=True)
            for index, name in enumerate(names):
                states = np.arange(100, dtype=np.float64).reshape(10, 10) + index
                (libero / "init_files/libero_spatial" / f"{name}.pruned_init").write_bytes(
                    archive(states)
                )
                (libero / "bddl_files/libero_spatial" / f"{name}.bddl").write_text("fake")
            config = root / "config.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "init_states": str(libero / "init_files"),
                        "bddl_files": str(libero / "bddl_files"),
                    }
                )
            )
            result = audit(root, checkpoint, libero, config, upstream)
            self.assertEqual(result["selected_task_state_indices"], 50)
            self.assertEqual(len(result["tasks"]), 10)
            self.assertEqual(result["checkpoint_file_count"], 1)
            self.assertEqual(result["checkpoint_bytes"], 8)
            self.assertFalse(result["launch_ready"])
            self.assertFalse(result["stage1_exit_certified"])
            self.assertFalse(result["seed_repeats_are_independent_states"])


if __name__ == "__main__":
    unittest.main()
