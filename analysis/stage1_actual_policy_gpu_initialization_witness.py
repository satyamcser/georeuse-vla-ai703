"""Witness one original private-policy GPU initialization with zero inference."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
REPO = ROOT / "repo"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_helpers = importlib.import_module("analysis.stage1_actual_policy_cpu_initialization_witness")
_launch = importlib.import_module("analysis.stage1_actual_policy_gpu_initialization_launch")
checked_json = _helpers.checked_json
file_snapshot = _helpers.file_snapshot
generated_bindings = _helpers.generated_bindings
sha256 = _helpers.sha256

UPSTREAM = ROOT / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
DYNAMIC_LOADER_SHA256 = "0e108a285459932569a86623fbd764f1266abc31ead4a5b7ee9967507bd684d2"


def runtime_source_difference(reader, values, cfg):
    """Recompute only the rejected source set for fail-closed diagnostics."""
    from georeuse.experiments import baseline_prismatic_runtime as runtime

    roles, configurations, libraries, _, _ = runtime.resolve_roles(
        values, cfg, reader._runtime._contract
    )
    graph = runtime.capture_runtime_graph(
        roles,
        enabled=True,
        configurations=configurations,
        libraries=libraries,
        generated_bindings=reader._runtime._generated_bindings,
    )
    try:
        actual = graph.validate()["source_pins"]
        actual.update(
            runtime.callable_source_pins(
                runtime.PrismaticRuntimeWitness,
                runtime.resolve_roles,
                runtime._typed,
            )
        )
        expected = reader._runtime._sources
        return {
            "missing": sorted(set(expected) - set(actual)),
            "unexpected": sorted(set(actual) - set(expected)),
            "actual_source_count": len(actual),
            "expected_source_count": len(expected),
            "actual_source_pins": dict(sorted(actual.items())),
        }
    finally:
        graph.close()


def require_environment(reference: dict, run_root: Path) -> None:
    selected = reference["selected_gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != selected:
        raise ValueError("Exactly the predeclared physical GPU must be visible")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError("Single-thread host environment required")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Offline model loading required")
    for name, relative in _launch.CACHE_DIRECTORIES.items():
        if Path(os.environ[name]).resolve() != run_root / relative:
            raise ValueError(f"Exact run-local path required before imports: {name}")
    config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    expected_config = reference["libero_config"]
    if (
        config.resolve() != run_root / "config/libero/config.yaml"
        or not config.is_file()
        or config.stat().st_size != expected_config["bytes"]
        or sha256(config) != expected_config["sha256"]
    ):
        raise ValueError("Pinned contained LIBERO configuration required")
    heavy = {"torch", "numpy", "transformers", "tokenizers"}
    if any(name.split(".", 1)[0] in heavy for name in sys.modules):
        raise ValueError("Heavy module imported before containment check")


def check_reference(reference: dict, manifest_sha256: str) -> None:
    required = {
        "schema": "stage1-actual-policy-gpu-initialization-reference-v1",
        "runtime_manifest_sha256": manifest_sha256,
        "device": "cuda:0",
        "initialize_calls": 1,
        "get_action_calls": 0,
        "inference_calls": 0,
        "required_prelaunch_compute_pids": [],
    }
    if any(reference.get(name) != value for name, value in required.items()):
        raise ValueError("Exact prior GPU initialization declaration required")
    if reference.get("selected_hostname") != socket.gethostname():
        raise ValueError("Witness host differs from the inventory declaration")
    integrity = reference.get("private_copy_integrity")
    prepared = reference.get("prepared")
    if (
        type(integrity) is not dict
        or type(prepared) is not dict
        or integrity.get("schema") != "stage1-private-copy-integrity-audit-v1"
        or integrity.get("evidence_valid") is not True
        or integrity.get("prepared_sha256") != reference["input_pins"].get("fresh_prepared")
        or integrity.get("staging_root") != prepared["plan"]["staging_root"]
        or integrity.get("checkpoint") != prepared["plan"]["checkpoint"]
        or integrity.get("private_file_count") != len(prepared["copied"])
        or integrity.get("private_copy_bytes") != prepared["plan"]["copy_bytes"]
        or any(
            integrity.get(name) is not True
            for name in (
                "source_tree_full_hashes_valid",
                "source_regular_files_only",
                "source_unchanged_after_copy",
                "private_tree_full_hashes_valid",
                "private_regular_files_only",
                "private_link_count_one",
                "private_distinct_source_inodes",
                "stage_membership_exact",
                "private_copy_materialized",
            )
        )
    ):
        raise ValueError("Pinned private-copy integrity evidence required")
    deadline = datetime.fromisoformat(reference["must_exit_by_utc"])
    if deadline <= datetime.now(timezone.utc):
        raise ValueError("Predeclared exit deadline has passed")
    own_path = Path(reference["runner"]["path"])
    helper_path = Path(reference["cpu_witness_helper"]["path"])
    if (
        own_path.resolve() != Path(__file__).resolve()
        or sha256(own_path) != reference["runner"]["sha256"]
        or helper_path.resolve() != Path(_helpers.__file__).resolve()
        or sha256(helper_path) != reference["cpu_witness_helper"]["sha256"]
    ):
        raise ValueError("Pinned GPU witness or imported helper source changed")


def class_export_diagnostic(values: tuple) -> dict:
    model, head, proprio, _, processor = values

    def child(owner, name):
        return vars(owner)["_modules"][name]

    def attr(owner, name):
        return vars(owner)[name]

    roles = {"model": model, "head": head, "proprio": proprio, "processor": processor}
    for name in ("vision_backbone", "projector", "language_model"):
        role = {"vision_backbone": "vision", "language_model": "language"}.get(name, name)
        roles[role] = child(model, name)
    roles["decoder"] = child(roles["language"], "model")
    roles["layers"] = child(roles["decoder"], "layers")
    for name in ("featurizer", "fused_featurizer"):
        roles[name] = child(roles["vision"], name)
    for name in ("image_processor", "tokenizer"):
        roles[name] = attr(processor, name)
    roles["model_config"] = attr(model, "config")
    roles["text_config"] = attr(roles["model_config"], "text_config")
    roles["language_config"] = attr(roles["language"], "config")

    expected = {
        "model": "OpenVLAForActionPrediction",
        "head": "L1RegressionActionHead",
        "proprio": "ProprioProjector",
        "processor": "PrismaticProcessor",
        "vision": "PrismaticVisionBackbone",
        "projector": "PrismaticProjector",
        "language": "LlamaForCausalLM",
        "decoder": "LlamaModel",
        "layers": "ModuleList",
        "featurizer": "VisionTransformer",
        "fused_featurizer": "VisionTransformer",
        "image_processor": "PrismaticImageProcessor",
        "tokenizer": "LlamaTokenizerFast",
        "model_config": "OpenVLAConfig",
        "text_config": "LlamaConfig",
        "language_config": "LlamaConfig",
    }
    rows = {}
    for role, name in expected.items():
        cls = type(roles[role])
        module_name = type.__getattribute__(cls, "__module__")
        qualname = type.__getattribute__(cls, "__qualname__")
        module = sys.modules.get(module_name)
        exported = None if module is None else vars(module).get(name)
        rows[role] = {
            "expected_name": name,
            "actual_qualname": qualname,
            "actual_class_id": id(cls),
            "direct_bases": [f"{base.__module__}.{base.__qualname__}" for base in cls.__bases__],
            "module": module_name,
            "module_present": module is not None,
            "exported_class_id": None if not isinstance(exported, type) else id(exported),
            "exported_identity_matches": exported is cls,
            "valid": qualname == name
            and (
                exported is cls
                or (
                    role == "model"
                    and isinstance(exported, type)
                    and cls.__bases__
                    == (
                        exported,
                        sys.modules["transformers.generation.utils"].GenerationMixin,
                    )
                )
            ),
        }
    layer_rows = []
    for index, layer in vars(roles["layers"])["_modules"].items():
        for role, value in (("layer", layer), ("attention", child(layer, "self_attn"))):
            cls = type(value)
            name = type.__getattribute__(cls, "__qualname__")
            module_name = type.__getattribute__(cls, "__module__")
            module = sys.modules.get(module_name)
            layer_rows.append(
                {
                    "index": index,
                    "role": role,
                    "name": name,
                    "module": module_name,
                    "module_present": module is not None,
                    "exported_identity_matches": module is not None
                    and vars(module).get(name) is cls,
                }
            )
    return {
        "scope": "read-only class export identity diagnostic; not acceptance authority",
        "roles": rows,
        "layers": layer_rows,
        "valid": all(row["valid"] for row in rows.values())
        and all(row["exported_identity_matches"] for row in layer_rows),
    }


def install_dynamic_class_observer(module):
    loader_path = Path(module.__file__).resolve()
    if sha256(loader_path) != DYNAMIC_LOADER_SHA256:
        raise ValueError("Pinned Transformers dynamic loader required")
    original = vars(module).get("get_class_in_module")
    if not callable(original):
        raise ValueError("Original dynamic class endpoint required")
    events = []

    def observe(*args, **kwargs):
        event = {
            "class_name": args[0] if args else kwargs.get("class_name"),
            "module_path": str(args[1] if len(args) > 1 else kwargs.get("module_path")),
            "force_reload": kwargs.get("force_reload", False),
        }
        try:
            cls = original(*args, **kwargs)
        except BaseException as error:
            event.update(
                {
                    "completed": False,
                    "error_type": type(error).__name__,
                }
            )
            events.append(event)
            raise
        loaded = sys.modules.get(cls.__module__)
        exported = None if loaded is None else vars(loaded).get(cls.__qualname__)
        event.update(
            {
                "completed": True,
                "error_type": None,
                "returned_module": cls.__module__,
                "returned_qualname": cls.__qualname__,
                "returned_class_id": id(cls),
                "module_id": None if loaded is None else id(loaded),
                "exported_class_id": None if not isinstance(exported, type) else id(exported),
                "exported_identity_matches": exported is cls,
                "module_hash": None
                if loaded is None
                else vars(loaded).get("__transformers_module_hash__"),
                "module_file": None if loaded is None else str(Path(loaded.__file__).resolve()),
                "module_file_sha256": None
                if loaded is None
                else sha256(Path(loaded.__file__).resolve()),
            }
        )
        events.append(event)
        return cls

    vars(module)["get_class_in_module"] = observe
    return original, observe, events, str(loader_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()

    reference = checked_json(args.reference, args.reference_sha256)
    check_reference(reference, args.manifest_sha256)
    run_root = args.run_root.resolve()
    if (
        run_root.parent != ROOT / "runs"
        or str(run_root) != reference.get("run_root")
        or not run_root.is_dir()
    ):
        raise ValueError("Existing unique contained witness root required")
    require_environment(reference, run_root)
    manifest = checked_json(args.manifest, args.manifest_sha256)
    output = run_root / "witness.json"
    if output.exists():
        raise ValueError("Witness output already exists")
    with (run_root / "runner_pid.txt").open("x") as sink:
        sink.write(f"{os.getpid()}\n")

    dynamic_root = Path(os.environ["HF_MODULES_CACHE"]).resolve()
    dynamic_before = file_snapshot(dynamic_root)
    started = time.monotonic()
    reader = controller = values = cfg = None
    original_initialize = original_dynamic_loader = dynamic_observer = torch = None
    dynamic_loader_module = None
    original_error = cleanup_error = None
    status = {
        "schema": "stage1-actual-policy-gpu-initialization-witness-v1",
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "reference_sha256": args.reference_sha256,
        "manifest_sha256": args.manifest_sha256,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu": reference["selected_physical_gpu"],
        "gpu_uuid": reference["selected_gpu_uuid"],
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
        import transformers.dynamic_module_utils
        import transformers.modeling_utils
        from experiments.robot import openvla_utils
        from experiments.robot.libero import run_libero_eval as upstream

        from baselines.vla_cache.run_libero_private_baseline import PrivateSetup
        from georeuse.experiments.baseline_full_policy import FullPolicyReader

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Exactly one preselected CUDA device must be visible")
        torch.cuda.set_device(0)
        torch.cuda.init()
        status["gpu_used"] = True
        status["logical_device"] = "cuda:0"
        status["gpu_name"] = torch.cuda.get_device_name(0)
        if status["gpu_name"] != reference["selected_gpu_name"]:
            raise ValueError("Torch-visible GPU name differs from inventory")

        original_initialize = upstream.initialize_model
        dynamic_loader_module = transformers.dynamic_module_utils
        (
            original_dynamic_loader,
            dynamic_observer,
            dynamic_class_events,
            dynamic_loader_path,
        ) = install_dynamic_class_observer(dynamic_loader_module)
        status["dynamic_loader_path"] = dynamic_loader_path
        status["dynamic_loader_sha256"] = DYNAMIC_LOADER_SHA256
        reader = FullPolicyReader(
            contract=reference["contract"],
            runtime_sources=reference["runtime_sources"],
            weight_references=reference["weight_references"],
            tokenizer_native_reference=reference["tokenizer_native_reference"],
            tokenizer_state_reference=reference["tokenizer_state_reference"],
            backend_native_reference=reference["backend_native_reference"],
            backend_flags=reference["backend_flags"],
            expected_sources=reference["expected_sources"],
            torch=torch,
            numpy=numpy,
            device="cuda:0",
            generated_bindings=generated_bindings(upstream, manifest),
            tokenizer_bindings={
                "tokenizer": (tokenizers, "Tokenizer", tokenizers.tokenizers, ("Tokenizer",))
            },
        )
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
        status["dynamic_class_events"] = dynamic_class_events
        diagnostic = class_export_diagnostic(values)
        diagnostic_path = run_root / "class_export_diagnostic.json"
        with diagnostic_path.open("x") as sink:
            json.dump(diagnostic, sink, indent=2, sort_keys=True, allow_nan=False)
            sink.write("\n")
        status["class_export_diagnostic_sha256"] = sha256(diagnostic_path)
        try:
            sources = controller.sources()
        except ValueError as error:
            if "Actual required-role source set differs" not in str(error):
                raise
            difference = runtime_source_difference(reader, values, cfg)
            difference_path = run_root / "runtime_source_difference.json"
            with difference_path.open("x") as sink:
                json.dump(difference, sink, indent=2, sort_keys=True, allow_nan=False)
                sink.write("\n")
            status["runtime_source_difference_sha256"] = sha256(difference_path)
            status["runtime_source_difference"] = difference
            raise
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
            raise ValueError("Exact single-read GPU checkpoint-consumption witness required")
    except BaseException as error:
        original_error = error
        status["raised_type"] = type(error).__name__
        status["raised_message"] = str(error)
        if controller is not None:
            status["private_setup_at_failure"] = controller.summary()
        if reader is not None:
            status["policy_reader_at_failure"] = reader.summary()
    finally:
        for owner in (controller, reader):
            if owner is not None:
                try:
                    owner.close()
                except BaseException as error:
                    cleanup_error = cleanup_error or error
                    status.setdefault("cleanup_errors", []).append(type(error).__name__)
        try:
            if original_initialize is not None:
                from experiments.robot.libero import run_libero_eval as upstream

                if upstream.initialize_model is not original_initialize:
                    raise ValueError("Owned initialization hooks were not restored")
            if dynamic_loader_module is not None:
                if vars(dynamic_loader_module).get("get_class_in_module") is not dynamic_observer:
                    raise ValueError("Owned dynamic class observer was replaced")
                vars(dynamic_loader_module)["get_class_in_module"] = original_dynamic_loader
                if (
                    vars(dynamic_loader_module).get("get_class_in_module")
                    is not original_dynamic_loader
                ):
                    raise ValueError("Owned dynamic class observer was not restored")
            values = cfg = controller = reader = None
            gc.collect()
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.synchronize(0)
                torch.cuda.empty_cache()
                status["cuda_memory_allocated_after_cleanup"] = torch.cuda.memory_allocated(0)
                status["cuda_memory_reserved_after_cleanup"] = torch.cuda.memory_reserved(0)
            if file_snapshot(dynamic_root) != dynamic_before:
                raise ValueError("Dynamic source cache changed during GPU witness")
            status["dynamic_cache_unchanged"] = True
            status["cleanup_verified"] = cleanup_error is None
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
    print(json.dumps({"witness": str(output), "sha256": sha256(output)}))


if __name__ == "__main__":
    main()
