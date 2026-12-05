"""Run one contained original private-policy CPU initialization, with no query."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import FunctionType

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
REPO = ROOT / "repo"
UPSTREAM = (
    ROOT / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b" / "src/openvla-oft"
)
MAX_JSON = 32 * 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_json(path, expected):
    path = path.resolve()
    if not path.is_relative_to(ROOT) or not path.is_file() or path.stat().st_size > MAX_JSON:
        raise ValueError("Bounded contained reference required")
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    if hashlib.sha256(payload).hexdigest() != expected or (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("Reference content changed")
    return json.loads(payload)


def file_snapshot(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Dynamic cache acquired a symlink")
        if path.is_file():
            stat = path.stat()
            result[str(path)] = {
                "sha256": sha256(path),
                "bytes": stat.st_size,
                "inode": [stat.st_dev, stat.st_ino],
                "links": stat.st_nlink,
            }
    return result


def generated_bindings(upstream, manifest):
    entries = manifest["classes"]["experiments.robot.libero.run_libero_eval.GenerateConfig"]
    result = []
    for name in ("__init__", "__repr__", "__eq__"):
        exposed = vars(upstream.GenerateConfig)[name]
        function = exposed.__dict__.get("__wrapped__", exposed)
        if type(function) is not FunctionType or function.__code__.co_filename != "<string>":
            raise ValueError("Exact generated config implementation required")
        sources = entries["methods"][name]["generated_sources"]
        result.append(
            (
                function,
                function.__code__,
                function.__globals__,
                function.__defaults__,
                function.__kwdefaults__,
                tuple((path, manifest["sources"][path]["sha256"]) for path in sources),
            )
        )
    return tuple(result)


def require_environment():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CUDA must be hidden before imports")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError("Single-thread CPU environment required")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Offline model loading required")
    for name in (
        "TMPDIR",
        "PYTHONPYCACHEPREFIX",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "HF_HOME",
        "TRANSFORMERS_CACHE",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "LIBERO_CONFIG_PATH",
    ):
        value = Path(os.environ[name]).resolve()
        if not value.is_relative_to(ROOT):
            raise ValueError(f"Contained path required before imports: {name}")
    if any(
        name.split(".", 1)[0] in {"torch", "numpy", "transformers", "tokenizers"}
        for name in sys.modules
    ):
        raise ValueError("Heavy module imported before containment check")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    require_environment()
    run_root = args.run_root.resolve()
    if not run_root.is_relative_to(ROOT / "runs") or not run_root.is_dir():
        raise ValueError("Existing unique contained witness root required")
    output = run_root / "witness.json"
    if output.exists():
        raise ValueError("Witness output already exists")
    with (run_root / "runner_pid.txt").open("x") as sink:
        sink.write(f"{os.getpid()}\n")
    reference = checked_json(args.reference, args.reference_sha256)
    manifest = checked_json(args.manifest, args.manifest_sha256)
    if (
        reference.get("schema") != "stage1-actual-policy-cpu-initialization-reference-v1"
        or reference.get("runtime_manifest_sha256") != args.manifest_sha256
        or reference.get("device") != "cpu"
        or reference.get("initialize_calls") != 1
        or reference.get("get_action_calls") != 0
        or reference.get("inference_calls") != 0
    ):
        raise ValueError("Exact prior CPU initialization declaration required")
    dynamic_root = Path(os.environ["HF_MODULES_CACHE"]).resolve()
    dynamic_before = file_snapshot(dynamic_root)
    started = time.monotonic()
    reader = controller = values = None
    original_initialize = None
    original_error = cleanup_error = None
    status = {
        "schema": "stage1-actual-policy-cpu-initialization-witness-v1",
        "pid": os.getpid(),
        "hostname": os.uname().nodename,
        "reference_sha256": args.reference_sha256,
        "manifest_sha256": args.manifest_sha256,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "initialize_calls_requested": 1,
        "get_action_calls_requested": 0,
        "inference_calls_requested": 0,
        "initialize_returned": False,
        "post_setup_verified": False,
        "cleanup_verified": False,
        "gpu_used": False,
        "stage1_exit_certified": False,
    }
    try:
        os.chdir(UPSTREAM)
        sys.path[:0] = [
            str(UPSTREAM),
            str(REPO),
            str(ROOT / "third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01"),
        ]
        import numpy
        import tokenizers
        import tokenizers.tokenizers
        import torch
        import transformers.modeling_utils
        from experiments.robot import openvla_utils
        from experiments.robot.libero import run_libero_eval as upstream

        from baselines.vla_cache.run_libero_private_baseline import PrivateSetup
        from georeuse.experiments.baseline_full_policy import FullPolicyReader

        if torch.cuda.is_initialized() or torch.cuda.device_count() != 0:
            raise ValueError("CPU witness observed an initialized or visible CUDA device")
        original_initialize = upstream.initialize_model
        options = {
            "contract": reference["contract"],
            "runtime_sources": reference["runtime_sources"],
            "weight_references": reference["weight_references"],
            "tokenizer_native_reference": reference["tokenizer_native_reference"],
            "tokenizer_state_reference": reference["tokenizer_state_reference"],
            "backend_native_reference": reference["backend_native_reference"],
            "backend_flags": reference["backend_flags"],
            "expected_sources": reference["expected_sources"],
            "torch": torch,
            "numpy": numpy,
            "device": "cpu",
            "generated_bindings": generated_bindings(upstream, manifest),
            "tokenizer_bindings": {
                "tokenizer": (
                    tokenizers,
                    "Tokenizer",
                    tokenizers.tokenizers,
                    ("Tokenizer",),
                )
            },
        }
        reader = FullPolicyReader(**options)
        endpoints = {
            "model": (transformers.modeling_utils, "load_state_dict", "checkpoint_file"),
            "components": (openvla_utils, "load_component_state_dict", "checkpoint_path"),
        }
        requirements = {
            role: {path: tuple(bounds) for path, bounds in paths.items()}
            for role, paths in reference["loader_requirements"].items()
        }
        controller = PrivateSetup(
            upstream,
            reference["prepared"],
            reference["model_source_pins"],
            endpoints,
            requirements,
            reader.read,
            reference["expected_setup_sources"],
            reference["expected_sources"],
            reference["expected_config"],
            run_root / "evidence",
            runtime_status=reader.summary,
            consumption_reference=reference["consumption_reference"],
        )
        cfg = upstream.GenerateConfig(
            pretrained_checkpoint=reference["checkpoint"],
            use_vla_cache=False,
            model_family="openvla",
            use_l1_regression=True,
            use_diffusion=False,
            use_film=False,
            num_images_in_input=2,
            use_proprio=True,
            load_in_8bit=False,
            load_in_4bit=False,
            task_suite_name="libero_spatial",
            use_wandb=False,
            seed=7,
            local_log_dir=str(run_root / "logs"),
        )
        values = upstream.initialize_model(cfg)
        status["initialize_returned"] = True
        status["return_tuple_length"] = len(values) if type(values) is tuple else None
        sources = controller.sources()
        status["post_setup_verified"] = True
        status["runtime_source_count"] = len(reference["runtime_sources"])
        status["full_policy_source_count"] = len(sources)
        status["private_setup"] = controller.summary()
        status["policy_reader"] = reader.summary()
        if (
            status["private_setup"].get("checkpoint_consumption_verified") is not True
            or status["private_setup"].get("reads") != 1
            or status["policy_reader"].get("reads") != 1
        ):
            raise ValueError("Exact single-read checkpoint-consumption witness required")
    except BaseException as error:
        original_error = error
        status["raised_type"] = type(error).__name__
        status["raised_message"] = str(error)
    finally:
        if controller is not None:
            try:
                controller.close()
            except BaseException as error:
                cleanup_error = cleanup_error or error
                status.setdefault("cleanup_errors", []).append(type(error).__name__)
        if reader is not None:
            try:
                reader.close()
            except BaseException as error:
                cleanup_error = cleanup_error or error
                status.setdefault("cleanup_errors", []).append(type(error).__name__)
        try:
            if original_initialize is not None:
                from experiments.robot.libero import run_libero_eval as upstream

                if upstream.initialize_model is not original_initialize:
                    raise ValueError("Owned initialization hooks were not restored")
            values = controller = reader = None
            gc.collect()
            dynamic_after = file_snapshot(dynamic_root)
            if dynamic_after != dynamic_before:
                raise ValueError("Dynamic source cache changed during CPU witness")
            status["cleanup_verified"] = cleanup_error is None
            status["dynamic_cache_unchanged"] = True
        except BaseException as error:
            cleanup_error = cleanup_error or error
            status.setdefault("cleanup_errors", []).append(type(error).__name__)
        status["elapsed_seconds"] = time.monotonic() - started
        status["evidence_valid"] = (
            original_error is None
            and cleanup_error is None
            and status["initialize_returned"]
            and status["post_setup_verified"]
            and status["cleanup_verified"]
        )
        with output.open("x") as sink:
            json.dump(status, sink, indent=2, sort_keys=True, allow_nan=False)
            sink.write("\n")
    if original_error is not None:
        raise original_error
    if cleanup_error is not None:
        raise cleanup_error
    print(
        json.dumps(
            {
                "witness": str(output),
                "elapsed_seconds": status["elapsed_seconds"],
                "evidence_valid": status["evidence_valid"],
            }
        )
    )


if __name__ == "__main__":
    main()
