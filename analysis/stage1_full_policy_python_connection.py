"""Actual config-class diagnostic only; never a policy or positive launch book."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from types import FunctionType

from analysis.stage1_full_policy_processor_connection import (
    REMOTE,
    configure,
    digest,
    identities,
    read_input,
)


def connection(book, job):
    pins = book["source_pins"]
    for filename, expected in pins.items():
        path = Path(filename)
        if path.resolve() != path or not path.is_relative_to(REMOTE) or digest(path) != expected:
            raise ValueError("Independent source/input changed before class imports")
    config = Path(book["libero_config"]["path"])
    if (
        config.resolve() != config
        or not config.is_relative_to(REMOTE)
        or digest(config) != book["libero_config"]["sha256"]
    ):
        raise ValueError("Pinned original LIBERO configuration changed")
    if (Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml").exists():
        raise ValueError("Exclusive owned LIBERO configuration output required")
    shutil.copyfile(config, Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml")
    checkpoint = Path(book["checkpoint"])
    if checkpoint.resolve() != checkpoint or not checkpoint.is_relative_to(REMOTE / "third_party"):
        raise ValueError("Canonical original project checkpoint required")
    before = identities(checkpoint)
    upstream_path = Path(book["upstream_dir"])
    if upstream_path.resolve() != upstream_path or not upstream_path.is_relative_to(REMOTE):
        raise ValueError("Canonical contained original upstream required")
    cwd, paths = Path.cwd(), list(sys.path)
    search = [Path(path) for path in book["import_paths"]]
    if (
        not search
        or upstream_path not in search
        or any(
            path.resolve() != path or not path.is_relative_to(REMOTE) or not path.is_dir()
            for path in search
        )
    ):
        raise ValueError("Independent original project import paths required")
    try:
        os.chdir(upstream_path)
        sys.path[:0] = [str(path) for path in search]
        from georeuse.experiments.baseline_python_reference import PythonReferenceWitness, _origin
        from georeuse.experiments.contained_import_logging import contained_robosuite_logging

        with contained_robosuite_logging(job / "import-logs"):
            upstream = importlib.import_module(book["module"])
        import numpy as np
        import torch

        if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
            raise ValueError("Original CPU/no-Torch-CUDA/thread contract differs")
        if (
            str(Path(upstream.__file__).resolve()) != book["module_file"]
            or digest(Path(upstream.__file__)) != pins[book["module_file"]]
        ):
            raise ValueError("Actual original evaluator module differs from independent pin")
        cls = vars(upstream)[book["class"]]
        methods = {
            name: function for name, function in vars(cls).items() if type(function) is FunctionType
        }
        rng = random.getstate(), torch.get_rng_state().clone(), np.random.get_state()
        origins = {name: _origin(function) for name, function in methods.items()}
        filenames = {name: function.__code__.co_filename for name, function in methods.items()}
        with (job / "actual-class-origins.json").open("x") as sink:
            json.dump(
                {
                    "class": cls.__module__ + "." + cls.__qualname__,
                    "mro": [base.__module__ + "." + base.__qualname__ for base in cls.__mro__],
                    "methods": origins,
                    "raw_code_filenames": filenames,
                    "candidate_diagnostic_not_reference_authority": True,
                },
                sink,
                indent=2,
            )
        generated_passed = False
        gate_error = None
        if book.get("generated_validation") is True:
            from georeuse.experiments.baseline_runtime_capture import _inspect_callables

            if book.get("planned_generated_controls") != 1:
                raise ValueError("One independently declared generated-config control required")
            witness = PythonReferenceWitness(book["diagnostic_reference"])
            try:
                witness.validate()
                if len(witness.generated_bindings) != 3:
                    raise ValueError("All three generated config method bindings required")
                _inspect_callables(methods.values(), generated_bindings=witness.generated_bindings)
                witness.validate()
                _inspect_callables(methods.values(), generated_bindings=witness.generated_bindings)
                generated_passed = True
            finally:
                witness.close()
        else:
            try:
                witness = PythonReferenceWitness(book["diagnostic_reference"])
            except ValueError as error:
                gate_error = {"type": type(error).__name__, "message": str(error)}
            else:
                witness.close()
                raise ValueError(
                    "Unexpected acceptance of predeclared source-only negative control"
                )
            if gate_error["message"] != "Independent class method source origins differ":
                raise ValueError("Unexpected negative diagnostic failure: " + gate_error["message"])
        if set(origins) != set(book["expected_generated_methods"]):
            raise ValueError("Actual config generated methods differ from independent declaration")
        now = np.random.get_state()
        if (
            random.getstate() != rng[0]
            or not torch.equal(torch.get_rng_state(), rng[1])
            or now[0] != rng[2][0]
            or not np.array_equal(now[1], rng[2][1])
            or now[2:] != rng[2][2:]
        ):
            raise ValueError("Class diagnostic changed RNG state")
        if identities(checkpoint) != before or any(digest(Path(p)) != h for p, h in pins.items()):
            raise ValueError("Source/checkpoint metadata changed during class diagnostic")
        return {
            "diagnostic_completed": True,
            "required_python_gate_passed": False,
            "generated_config_reference_and_source_reader_passed": generated_passed,
            "negative_control": gate_error,
            "generated_method_origins": origins,
            "raw_code_filenames": filenames,
            "source_pins_unchanged": True,
            "original_checkpoint_stat_membership_unchanged": True,
            "rng_unchanged_during_diagnostic": True,
            "actual_config_constructions": 0,
            "actual_initialize_calls": 0,
            "actual_get_action_calls": 0,
            "complete_policy_reference_available": False,
            "gpu_job": False,
            "torch_cuda_initialized": torch.cuda.is_initialized(),
            "stage1_exit_certified": False,
        }
    finally:
        os.chdir(cwd)
        sys.path[:] = paths


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--book", type=Path)
    parser.add_argument("--book-sha256")
    parser.add_argument("--runroot", type=Path)
    args = parser.parse_args(argv)
    if not args.execute:
        return 0
    if args.book is None or args.book_sha256 is None or args.runroot is None:
        raise ValueError("Explicit independent source book/runroot required")
    book = read_input({"path": str(args.book), "sha256": args.book_sha256})
    configure(args.runroot)
    started = time.perf_counter()
    status = {
        "scope": (
            "original generated config reference/source-reader connection only"
            if book.get("generated_validation") is True
            else "original config-class generated-code negative diagnostic only"
        ),
        "diagnostic_completed": False,
        "required_python_gate_passed": False,
        "own_runner_exited": False,
        "stage1_exit_certified": False,
    }
    try:
        status.update(connection(book, args.runroot))
        return 0
    except BaseException as error:
        status.update(error_type=type(error).__name__, error_message=str(error))
        raise
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        with (args.runroot / "python-class-status.json").open("x") as sink:
            json.dump(status, sink, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
