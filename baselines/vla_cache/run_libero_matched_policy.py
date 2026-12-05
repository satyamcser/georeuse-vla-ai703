"""Construct the actual live policy observers for a guarded matched case."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

from analysis.stage1_baseline_timing_report import require
from baselines.vla_cache.run_libero_matched_connection import run_matched_private_case
from baselines.vla_cache.run_libero_private_baseline import PrivateSetup
from baselines.vla_cache.run_libero_subset_eval import CandidateHooks
from georeuse.experiments.baseline_checkpoint_calls import CheckpointCallCapture
from georeuse.experiments.baseline_checkpoint_layout import ROOTS
from georeuse.experiments.baseline_full_policy import FullPolicyReader
from georeuse.experiments.baseline_prismatic_runtime import CLASSES, resolve_roles
from georeuse.experiments.baseline_python_reference import PythonReferenceWitness
from georeuse.experiments.baseline_query_timing import BaselineQueryTiming
from georeuse.experiments.baseline_runtime_capture import BaselineRuntimeCapture


def run_matched_policy_case(
    modules, args, private_options, *, python_reference, policy_options, consumption_reference,
    loader_requirements, guard_initialize, guard_runtime, record_root, observer_control_mode=None,
):
    """Run from the process whose import, staging and device gates already passed."""
    controllers = {
        "owner_private_setup": PrivateSetup,
        "owner_runtime_capture": BaselineRuntimeCapture,
        "owner_checkpoint_calls": CheckpointCallCapture,
        "owner_query_timing": BaselineQueryTiming,
        "owner_evaluator_hooks": CandidateHooks,
    }
    require(
        not {"torch", "numpy", "tokenizer_bindings", "device", "generated_bindings"}
        & policy_options.keys(),
        "Policy reference cannot replace installed runtime modules or device",
    )
    require(
        not {"loader_endpoints", "loader_requirements", "consumption_reference", "synchronize",
             "observer_control"}
        & private_options.keys(),
        "Private reference cannot replace original loader or synchronization bindings",
    )
    torch = modules["torch"]
    tokenizer = modules["tokenizers"]
    upstream = modules["experiments.robot.libero.run_libero_eval"]
    model_loaders = modules["transformers.modeling_utils"]
    component_loaders = modules["experiments.robot.openvla_utils"]
    endpoints = {
        "model": (model_loaders, "load_state_dict", "checkpoint_file"),
        "components": (component_loaders, "load_component_state_dict", "checkpoint_path"),
    }
    require(set(loader_requirements) == set(endpoints), "Exact two original loader roles required")
    requirements = {
        name: {path: tuple(bounds) for path, bounds in files.items()}
        for name, files in loader_requirements.items()
    }
    root = Path(record_root)
    evidence = Path(private_options["evidence_root"])
    require(
        root == root.resolve() and root.is_dir()
        and any(root != allowed and root.is_relative_to(allowed) for allowed in ROOTS)
        and evidence == evidence.resolve() and evidence != root and evidence.is_relative_to(root)
        and not evidence.exists(),
        "Original matched case and fresh evidence roots required",
    )
    raised = None
    cleanup_errors = []
    readers = {}

    def retain_status(name, reader):
        readers[name] = reader
        try:
            reader.close()
        except Exception as error:
            cleanup_errors.append(f"{name} close failed: {type(error).__name__}: {error}")

    try:
        with ExitStack() as stack:
            python = PythonReferenceWitness(python_reference)
            stack.callback(retain_status, "python", python)
            require(
                set(CLASSES) | {"cfg"} <= python.classes.keys()
                and all(python.classes.get(name) is cls for name, cls in controllers.items()),
                "Python witness does not bind the required policy and observer classes",
            )
            originals = {
                "initialize": upstream.initialize_model,
                "get_action": upstream.get_action,
                "run_task": upstream.run_task,
                "run_episode": upstream.run_episode,
                "load_initial_states": upstream.load_initial_states,
                "model_loader": model_loaders.load_state_dict,
                "component_loader": component_loaders.load_component_state_dict,
                "matched_case_connection": run_matched_private_case,
            }
            require(
                all(python.endpoints.get(name) is original for name, original in originals.items()),
                "Python witness does not bind the original evaluator and loader endpoints",
            )
            reader = FullPolicyReader(
                **policy_options,
                generated_bindings=python.generated_bindings,
                torch=torch, numpy=modules["numpy"], device="cuda:0",
                tokenizer_bindings={
                    "tokenizer": (tokenizer, "Tokenizer", modules["tokenizers.tokenizers"], ("Tokenizer",))
                },
            )
            stack.callback(retain_status, "policy", reader)

            def read_roles(values, cfg):
                return resolve_roles(values, cfg, policy_options["contract"])[0]

            control = None
            if observer_control_mode is not None:
                from analysis.stage1_observer_control_capture import ObserverControlCapture

                control = ObserverControlCapture(
                    originals["get_action"], python.classes["model"].predict_action,
                    torch, observer_control_mode,
                )
            return run_matched_private_case(
                modules, args, {
                    **private_options,
                    "loader_endpoints": endpoints, "loader_requirements": requirements,
                    "consumption_reference": consumption_reference, "synchronize": torch.cuda.synchronize,
                    "observer_control": control,
                },
                witness=python, reader=reader, read_roles=read_roles,
                guard_initialize=guard_initialize, guard_runtime=guard_runtime,
            )
    except BaseException as error:
        raised = error
        raise
    finally:
        try:
            destination = evidence if evidence.is_dir() else root
            with (destination / "matched-policy-status.json").open("x") as sink:
                json.dump({
                    **{name: reader.summary() for name, reader in readers.items()},
                    "cleanup_errors": cleanup_errors,
                    "raised_type": type(raised).__name__ if raised is not None else None,
                }, sink, indent=2, sort_keys=True, allow_nan=False)
                sink.write("\n")
        except Exception as error:
            cleanup_errors.append(f"Observer status write failed: {type(error).__name__}: {error}")
        if cleanup_errors and raised is None:
            raise ValueError("; ".join(cleanup_errors))
