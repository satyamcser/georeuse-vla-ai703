"""Tiny hybrid CPU component fixture, explicitly not a loaded VLA baseline."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import sys
import traceback
import typing
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def ast_scope(path, names, namespace, label, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Pinned component source changed before AST fixture setup")
    nodes = [
        node
        for node in ast.parse(data).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    if {node.name for node in nodes} != set(names):
        raise ValueError("Required exact source definitions missing")
    module = ModuleType(label)
    module.__file__ = str(path)
    module.__dict__.update(namespace)
    if label in sys.modules:
        raise ValueError("Unique CPU AST module label required")
    sys.modules[label] = module
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), module.__dict__)
    return module


def probe():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Explicitly hidden CUDA required for CPU component fixture")
    allowed_root = ROOT.parent if ROOT == Path("/rhome/satyam/projects/georeuse-vla/repo") else ROOT
    for name in ("HF_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TMPDIR", "PYTHONPYCACHEPREFIX"):
        path = os.environ.get(name)
        if not path or not Path(path).resolve().is_relative_to(allowed_root):
            raise ValueError("Contained remote cache/config environment required before imports")
    import torch
    import torch.nn as nn
    from test_baseline_prismatic_runtime import fixture, source_reference
    from timm.models.vision_transformer import VisionTransformer
    from transformers import LlamaConfig, LlamaForCausalLM

    from georeuse.experiments.baseline_prismatic_runtime import capture_prismatic_runtime
    from georeuse.experiments.baseline_runtime_capture import callable_source_pins

    if torch.cuda.is_initialized():
        raise ValueError("CPU fixture must never initialize CUDA")
    source_record = json.loads(
        (ROOT / "analysis/stage1_baseline_prismatic_provider_sources_20261011.json").read_text()
    )
    selected = {Path(path).name: (Path(path), pin) for path, pin in source_record["files"].items()}
    pre_sources = callable_source_pins(
        nn.Module,
        LlamaConfig,
        LlamaForCausalLM,
        VisionTransformer,
        fixture,
        source_reference,
        ast_scope,
        probe,
    )
    for path, pin in source_record["files"].items():
        if path in pre_sources and pre_sources[path] != pin["sha256"]:
            raise ValueError("Actual CPU component import source differs from pinned snapshot")
    action_path, action_pin = selected["action_heads.py"]
    project_path, project_pin = selected["projectors.py"]
    heads = ast_scope(
        action_path,
        {"MLPResNetBlock", "MLPResNet", "L1RegressionActionHead"},
        {"nn": nn, "torch": torch, "ACTION_DIM": 7, "NUM_ACTIONS_CHUNK": 8},
        "georeuse_stage1_cpu_action_heads",
        action_pin["sha256"],
    )
    projectors = ast_scope(
        project_path,
        {"ProprioProjector"},
        {"nn": nn, "torch": torch},
        "georeuse_stage1_cpu_proprio",
        project_pin["sha256"],
    )
    modeling_path = project_path.parent.parent / "extern/hf/modeling_prismatic.py"
    unpack = ast_scope(
        modeling_path,
        {"unpack_tuple"},
        {"Callable": typing.Callable, "Any": typing.Any, "Tuple": tuple},
        "georeuse_stage1_cpu_unpack",
        "58011d78a27a1b44a8729052b5fd8e06c4dec79fe531e3c91ef91538ccdc1e3a",
    )
    pre_sources.update(
        callable_source_pins(
            heads.L1RegressionActionHead, projectors.ProprioProjector, unpack.unpack_tuple
        )
    )
    values, cfg, roles, contract = fixture()
    text = dict(contract["fields"]["text_config"])
    llm_config = LlamaConfig(**text)
    llm_config._attn_implementation = (
        "sdpa"  # Declared tiny fixture branch only, not a policy repair.
    )
    language = LlamaForCausalLM(llm_config)
    head = heads.L1RegressionActionHead(input_dim=8, hidden_dim=8, action_dim=7)
    proprio = projectors.ProprioProjector(llm_dim=8, proprio_dim=8)
    roles["model"]._modules["language_model"] = language
    roles["model_config"].text_config = llm_config
    for index, role in enumerate(("featurizer", "fused_featurizer")):
        dimension = contract["fields"][role]["embed_dim"]
        depth = contract["vision_blocks"][index]
        vision = VisionTransformer(
            img_size=16, patch_size=4, embed_dim=dimension, depth=depth, num_heads=1, num_classes=0
        )
        from functools import partial

        vision.forward = unpack.unpack_tuple(partial(vision.get_intermediate_layers, n={depth - 2}))
        roles["vision"]._modules[role] = vision
    values = (values[0], head, proprio, None, values[4])
    # Fixture construction creates fresh CPU parameters; only observation is tested below.
    rng = torch.random.get_rng_state()
    python_rng = random.getstate()
    cuda_before = torch.cuda.is_initialized()
    reference = source_reference(values, cfg, contract)
    witness = capture_prismatic_runtime(contract, reference, enabled=True)
    try:
        first = witness.read(values, cfg)
        second = witness.read(values, cfg)
        if first != second:
            raise ValueError("CPU source discovery/reader repeat differs")
    finally:
        witness.close()
    unchanged = torch.equal(rng, torch.random.get_rng_state()) and python_rng == random.getstate()
    if not unchanged or torch.cuda.is_initialized():
        raise ValueError("Tiny CPU fixture observer changed RNG/CUDA state")
    return {
        "scope": (
            "tiny CPU hybrid: actual Llama/TIMM and AST L1/proprio; synthetic VLA/processor roots"
        ),
        "valid_within_fixture_scope": True,
        "observer": witness.summary(),
        "pre_fixture_source_pins": pre_sources,
        "observed_source_pins": first,
        "torch_version": torch.__version__,
        "rng_unchanged_during_observation": unchanged,
        "cuda_initialized_before_observation": cuda_before,
        "cuda_initialized_after": torch.cuda.is_initialized(),
        "model_forward_calls": 0,
        "gpu_launches": 0,
        "checkpoint_weight_files_loaded": 0,
        "discovery_is_independent_live_reference": False,
        "actual_vla_provider_validated": False,
        "native_backend_verified": False,
        "checkpoint_consumption_verified": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("New exclusive project analysis output required")
    try:
        record = probe()
    except BaseException as error:
        record = {
            "valid_within_fixture_scope": False,
            "error_type": type(error).__name__,
            "traceback": traceback.format_exc(),
            "gpu_launches": 0,
            "actual_vla_provider_validated": False,
            "stage1_exit_certified": False,
        }
        with output.open("x") as sink:
            json.dump(record, sink, indent=2)
        raise
    with output.open("x") as sink:
        json.dump(record, sink, indent=2)
    print(
        json.dumps(
            {
                "sources": len(record["observed_source_pins"]),
                "valid_within_fixture_scope": True,
                "gpu_launches": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
