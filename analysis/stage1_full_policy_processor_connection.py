"""Original get_processor CPU connection; no policy initialization or launch authority."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
ROOT = Path(__file__).resolve().parents[1]
LIMIT = 16 * 1024 * 1024


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_input(pin):
    path = Path(pin["path"])
    if path.resolve() != path or not path.is_relative_to(REMOTE):
        raise ValueError("Canonical contained input required")
    before = path.stat()
    if before.st_size > LIMIT or digest(path) != pin["sha256"]:
        raise ValueError("Bounded pinned input required")
    data = path.read_text()
    after = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if (
        any(getattr(before, name) != getattr(after, name) for name in fields)
        or digest(path) != pin["sha256"]
    ):
        raise ValueError("Input changed during read")
    return json.loads(data)


def identities(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Original checkpoint symlink refused")
        stat = path.stat()
        result[str(path.relative_to(root))] = (
            stat.st_dev,
            stat.st_ino,
            stat.st_mode,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
            stat.st_nlink,
        )
    return result


def check_fields(value, expected):
    from georeuse.experiments.baseline_runtime_graph import _literal, _raw

    raw = _raw(value)
    if any(name not in raw for name in expected):
        raise ValueError("Required processor field missing")
    actual = {name: raw[name] for name in expected}
    budget = {"nodes": 4096, "bytes": 2 * 1024 * 1024}
    if _literal(actual, dict(budget)) != _literal(expected, dict(budget)):
        raise ValueError("Independent processor field values differ")


def configure(job):
    if ROOT != REMOTE / "repo" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Contained original remote CPU entry required")
    if any(
        name.split(".")[0] in {"torch", "transformers", "tokenizers", "numpy", "timm"}
        for name in sys.modules
    ):
        raise ValueError("Containment must precede heavy imports")
    if job.resolve() != job or job.parent != REMOTE / "runs":
        raise ValueError("New direct project runroot required")
    job.mkdir(exist_ok=False)
    suffixes = {
        "TMPDIR": "tmp",
        "PYTHONPYCACHEPREFIX": "pycache",
        "XDG_CACHE_HOME": "cache",
        "XDG_CONFIG_HOME": "config",
        "HF_HOME": "hf",
        "HF_HUB_CACHE": "hf/hub",
        "HF_MODULES_CACHE": "hf/modules",
        "TRANSFORMERS_CACHE": "hf/transformers",
        "MPLCONFIGDIR": "matplotlib",
        "TORCH_HOME": "torch",
        "LIBERO_CONFIG_PATH": "libero",
    }
    for name, suffix in suffixes.items():
        path = job / suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_MODE"] = "disabled"
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]
    sys.dont_write_bytecode = True
    tempfile.tempdir = os.environ["TMPDIR"]


def connection(book, job):
    pins = book["source_pins"]
    for filename, expected in pins.items():
        path = Path(filename)
        if path.resolve() != path or not path.is_relative_to(REMOTE) or digest(path) != expected:
            raise ValueError("Declared source/input changed before imports")
    checkpoint = Path(book["checkpoint"])
    if checkpoint.resolve() != checkpoint or not checkpoint.is_relative_to(REMOTE / "third_party"):
        raise ValueError("Original pinned checkpoint required")
    contract = read_input(book["contract"])["contracts"]["full_inference"]
    previous = read_input(book["tokenizer_cpu_record"])
    native_reference = previous["native_export_manifest_before_tokenizer_construction"]
    state_path = Path(book["tokenizer_state"]["path"])
    if digest(state_path) != book["tokenizer_state"]["sha256"] or state_path.stat().st_size > LIMIT:
        raise ValueError("Independent complete tokenizer state changed")
    before = identities(checkpoint)
    cwd, paths = Path.cwd(), list(sys.path)
    upstream_path = Path(book["upstream_dir"])
    if upstream_path.resolve() != upstream_path or not upstream_path.is_relative_to(REMOTE):
        raise ValueError("Canonical pinned upstream required")
    os.chdir(upstream_path)
    sys.path.insert(0, str(upstream_path))
    witness = None
    try:
        from georeuse.experiments.baseline_runtime_capture import callable_source_pins
        from georeuse.experiments.baseline_tokenizer_state import capture_tokenizer_state
        from georeuse.experiments.contained_import_logging import contained_robosuite_logging

        with contained_robosuite_logging(job / "import-logs"):
            upstream = importlib.import_module("experiments.robot.openvla_utils")
        import numpy as np
        import tokenizers
        import torch

        if (
            torch.cuda.is_initialized()
            or torch.get_num_threads() != 1
            or str(upstream.DEVICE) != "cpu"
        ):
            raise ValueError("Original CPU/no-CUDA/thread contract differs")
        initial_sources = callable_source_pins(upstream.get_processor)
        if any(pins.get(path) != sha for path, sha in initial_sources.items()):
            raise ValueError("Original get_processor outside predeclared source book")
        auto = upstream.get_processor.__globals__["AutoProcessor"]
        api_path = str(Path(inspect.getsourcefile(auto)).resolve())
        if api_path not in pins or digest(Path(api_path)) != pins[api_path]:
            raise ValueError("Actual original AutoProcessor API outside predeclared book")
        for name in ("tokenizers", "tokenizers.tokenizers", "torch", "torch._C"):
            path = str(Path(sys.modules[name].__file__).resolve())
            if path not in pins or digest(Path(path)) != pins[path]:
                raise ValueError("Selected actual loaded module/image outside pinned book")
        setup_started = time.perf_counter()
        processor = upstream.get_processor(SimpleNamespace(pretrained_checkpoint=str(checkpoint)))
        setup_seconds = time.perf_counter() - setup_started
        if type(processor).__qualname__ != "PrismaticProcessor":
            raise ValueError("Original actual processor class differs")
        image, tokenizer = vars(processor)["image_processor"], vars(processor)["tokenizer"]
        if (
            type(image).__qualname__ != "PrismaticImageProcessor"
            or type(tokenizer).__qualname__ != "LlamaTokenizerFast"
        ):
            raise ValueError("Original actual processor components differ")
        cache = Path(os.environ["HF_MODULES_CACHE"])
        generated_sources = {}
        for filename in cache.rglob("*.py"):
            if filename.name == "__init__.py":
                if filename.stat().st_size:
                    raise ValueError("Unexpected nonempty dynamic package initializer")
            else:
                expected = book["dynamic_source_names"].get(filename.name)
                if expected is None or digest(filename) != expected:
                    raise ValueError(
                        "Generated processor source differs from prior checkpoint declaration"
                    )
            generated_sources[str(filename)] = digest(filename)
        class_sources = callable_source_pins(type(processor), type(image), type(tokenizer))
        for path, sha in class_sources.items():
            if pins.get(path, generated_sources.get(path)) != sha:
                raise ValueError("Actual component class outside independently pinned sources")
        observation_rng = (random.getstate(), torch.get_rng_state().clone(), np.random.get_state())
        bindings = {
            "tokenizer": (
                tokenizers,
                "Tokenizer",
                sys.modules["tokenizers.tokenizers"],
                ("Tokenizer",),
            )
        }
        witness = capture_tokenizer_state(
            bindings, native_reference, state_path.read_text(), enabled=True
        )
        for _ in range(2):
            check_fields(image, contract["fields"]["image_processor"])
            check_fields(tokenizer, contract["fields"]["tokenizer"])
            witness.read(tokenizer)
        if random.getstate() != observation_rng[0] or not torch.equal(
            torch.get_rng_state(), observation_rng[1]
        ):
            raise ValueError("Processor observation changed Python/Torch RNG")
        current_np = np.random.get_state()
        if (
            current_np[0] != observation_rng[2][0]
            or not np.array_equal(current_np[1], observation_rng[2][1])
            or current_np[2:] != observation_rng[2][2:]
        ):
            raise ValueError("Processor observation changed NumPy RNG")
        witness.close()
        if identities(checkpoint) != before:
            raise ValueError("Original checkpoint metadata/membership changed")
        if any(digest(Path(path)) != expected for path, expected in pins.items()):
            raise ValueError("Pinned sources/input changed during actual connection")
        return {
            "scope": "original get_processor/AutoProcessor CPU checkpoint connection only",
            "actual_original_get_processor_calls": 1,
            "processor_setup_seconds": setup_seconds,
            "image_fields_exact": True,
            "tokenizer_fields_exact": True,
            "tokenizer_state": witness.summary(),
            "class_sources": class_sources,
            "original_api_sources": {**initial_sources, api_path: pins[api_path]},
            "generated_sources": generated_sources,
            "source_pins_unchanged": True,
            "original_checkpoint_stat_membership_unchanged": True,
            "full_checkpoint_content_rehash_performed": False,
            "rng_unchanged_during_observation": True,
            "planned_reads": 2,
            "forward_calls": 0,
            "encoding_calls": 0,
            "policy_initialized": False,
            "gpu_initialized": torch.cuda.is_initialized(),
            "gpu_launch_authorized": False,
            "native_reference_is_prior_scoped_CPU_record_not_launch_authority": True,
            "complete_policy_source_book_available": False,
            "stage1_exit_certified": False,
        }
    finally:
        if witness is not None and not witness.closed:
            witness.close()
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
    record = {
        "scope": "original processor CPU connection only",
        "passed": False,
        "own_runner_exited": False,
    }
    started = time.perf_counter()
    try:
        record.update(connection(book, args.runroot))
        record["passed"] = True
        return 0
    except BaseException as error:
        record["error_type"] = type(error).__name__
        record["error_message"] = str(error)
        raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        with (args.runroot / "processor-status.json").open("x") as sink:
            json.dump(record, sink, indent=2, allow_nan=False)


if __name__ == "__main__":
    raise SystemExit(main())
