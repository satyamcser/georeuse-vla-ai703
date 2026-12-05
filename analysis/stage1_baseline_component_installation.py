"""CPU-only component installation control; not a full-policy loader witness."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
from collections import OrderedDict
from pathlib import Path

from analysis.stage1_baseline_checkpoint_metadata import checked_file
from analysis.stage1_baseline_component_references import (
    COMPONENTS,
    MAX_BYTES,
    REMOTE,
    ROOT,
    archive_contract,
    stream_sha,
    tensor_sha,
)
from analysis.stage1_baseline_input_audit import file_pin, identity
from analysis.stage1_baseline_prismatic_cpu_probe import ast_scope


def original_state_api(module, torch):
    stack, seen = [module], set()
    while stack:
        child = stack.pop()
        if id(child) in seen:
            continue
        seen.add(id(child))
        raw = object.__getattribute__(child, "__dict__")
        if any(
            getattr(type(child), name) is not getattr(torch.nn.Module, name)
            for name in (
                "state_dict",
                "_save_to_state_dict",
                "load_state_dict",
                "_load_from_state_dict",
            )
        ) or any(
            raw[name]
            for name in (
                "_state_dict_hooks",
                "_state_dict_pre_hooks",
                "_load_state_dict_pre_hooks",
                "_load_state_dict_post_hooks",
            )
        ):
            raise ValueError("Original hook-free CPU state reader/loader required")
        stack.extend(value for value in raw["_modules"].values() if value is not None)


def compare_installed(module, reference, torch):
    """Compare CPU BF16 state to previously saved independent cast references."""
    rows = reference.get("tensors") if type(reference) is dict else None
    if type(rows) is not dict or not 1 <= len(rows) <= 512:
        raise ValueError("Bounded independent component references required")
    original_state_api(module, torch)
    rng, py_rng = torch.get_rng_state().clone(), random.getstate()
    state = module.state_dict()
    if type(state) is not OrderedDict or set(state) != set(rows):
        raise ValueError("Installed component name denominator differs")
    total = 0
    for name, value in state.items():
        row = rows[name]
        if type(row) is not dict or type(row.get("shape")) is not list:
            raise ValueError("Explicit independent tensor metadata required")
        if (
            value.dtype is not torch.bfloat16
            or list(value.shape) != row["shape"]
            or tensor_sha(value, torch) != row.get("declared_cpu_bfloat16_bytes_sha256")
        ):
            raise ValueError("Installed CPU BF16 shape/dtype/bytes differ")
        total += value.numel() * value.element_size()
        if total > MAX_BYTES:
            raise ValueError("Installed CPU tensor bytes exceed budget")
    if not torch.equal(rng, torch.get_rng_state()) or py_rng != random.getstate():
        raise ValueError("Installed state observation changed RNG")
    return {"matched_entries": len(rows), "installed_bfloat16_bytes": total, "rng_unchanged": True}


def install_cpu_component(module, pin, reference, torch):
    original_state_api(module, torch)
    before = checked_file(pin["path"], pin)
    if pin["bytes"] > MAX_BYTES:
        raise ValueError("Bounded trusted component required")
    path = Path(pin["path"])
    with path.open("rb") as source:
        if identity(before) != identity(os.fstat(source.fileno())):
            raise ValueError("Opened component identity differs")
        if stream_sha(source) != pin["sha256"]:
            raise ValueError("Trusted component hash differs before loading")
        archive_contract(source)
        raw = torch.load(source, map_location="cpu", weights_only=True)
        if type(raw) not in (dict, OrderedDict) or not 1 <= len(raw) <= 512:
            raise ValueError("Explicit bounded component dictionary required")
        state = {}
        for key, value in raw.items():
            if type(key) is not str or not key:
                raise ValueError("Explicit component key required")
            name = key[7:] if key.startswith("module.") else key
            if not name or name in state:
                raise ValueError("Component prefix collision")
            state[name] = value
        result = module.load_state_dict(state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError("Strict component installation denominator differs")
        matched = compare_installed(module, reference, torch)
        if stream_sha(source) != pin["sha256"] or identity(before) != identity(
            os.fstat(source.fileno())
        ):
            raise ValueError("Component changed during CPU installation")
    if identity(before) != identity(path.stat()):
        raise ValueError("Component path changed during CPU installation")
    return {
        "checkpoint_pin": pin,
        "strict_load_missing_keys": [],
        "strict_load_unexpected_keys": [],
        **matched,
    }


def probe():
    if ROOT != REMOTE / "repo" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Original contained remote CPU entry required")
    for name in ("TMPDIR", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME"):
        if not Path(os.environ.get(name, "/")).resolve().is_relative_to(REMOTE):
            raise ValueError("Contained CPU caches required")
    delivery = json.loads(
        (ROOT / "analysis/stage1_baseline_component_delivery_20261011.json").read_text()
    )
    reference_path = ROOT / "analysis/stage1_baseline_component_actual_20261011.json"
    expected = delivery["hashes"][str(reference_path.relative_to(ROOT))]["sha256"]
    if hashlib.sha256(reference_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Previously completed component references changed")
    references = json.loads(reference_path.read_text())
    layout_path = (
        ROOT / "analysis/stage1_baseline_prismatic_provider_source_corrected_contract_20261011.json"
    )
    layout_bytes = layout_path.read_bytes()
    if (
        hashlib.sha256(layout_bytes).hexdigest()
        != delivery["hashes"][str(layout_path.relative_to(ROOT))]["sha256"]
    ):
        raise ValueError("Independent source-derived component dimensions changed")
    fields = json.loads(layout_bytes)["contracts"]["full_inference"]["fields"]
    llm_dim = fields["model"]["llm_dim"]
    action_dim = fields["head"]["action_dim"]
    proprio_dim = fields["proprio"]["proprio_dim"]
    if (llm_dim, action_dim, proprio_dim) != (4096, 7, 8):
        raise ValueError("Explicit predeclared component dimensions differ")
    sources = dict(references["library_pins"])
    prior = json.loads(
        (
            ROOT / "analysis/stage1_baseline_prismatic_provider_cpu_probe_initial_20261011.json"
        ).read_text()
    )
    for path, digest in prior["observed_source_pins"].items():
        if "/torch/" in path:
            pin = file_pin(path, REMOTE)
            if pin["sha256"] != digest:
                raise ValueError("Previously pinned Torch component source changed")
            sources[path] = pin
    component_sources = json.loads(
        (ROOT / "analysis/stage1_baseline_prismatic_provider_sources_20261011.json").read_text()
    )["files"]
    selected = {}
    for path, recorded in component_sources.items():
        if Path(path).name in ("action_heads.py", "projectors.py", "constants.py"):
            pin = file_pin(path, REMOTE)
            if pin["sha256"] != recorded["sha256"]:
                raise ValueError("Actual pinned component class source changed")
            sources[path] = pin
            selected[Path(path).name] = pin
    for path, pin in sources.items():
        if file_pin(path, REMOTE) != pin:
            raise ValueError("Required CPU source/image changed before import")
    import torch
    import torch.nn as nn

    for name in (
        "torch",
        "torch.serialization",
        "torch._weights_only_unpickler",
        "torch._C",
        "torch.nn.modules.module",
    ):
        if str(Path(sys.modules[name].__file__).resolve()) not in sources:
            raise ValueError("Actual component Torch module source missing")
    if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
        raise ValueError("Uninitialized CUDA/one CPU thread required")
    heads = ast_scope(
        Path(selected["action_heads.py"]["path"]),
        {"MLPResNetBlock", "MLPResNet", "L1RegressionActionHead"},
        {"nn": nn, "torch": torch, "ACTION_DIM": action_dim, "NUM_ACTIONS_CHUNK": 8},
        "georeuse_stage1_install_action",
        selected["action_heads.py"]["sha256"],
    )
    proprio = ast_scope(
        Path(selected["projectors.py"]["path"]),
        {"ProprioProjector"},
        {"nn": nn, "torch": torch},
        "georeuse_stage1_install_proprio",
        selected["projectors.py"]["sha256"],
    )
    rng, py_rng = torch.get_rng_state().clone(), random.getstate()
    records = {}
    with torch.random.fork_rng(devices=[]):
        for name in COMPONENTS:
            module = (
                heads.L1RegressionActionHead(
                    input_dim=llm_dim, hidden_dim=llm_dim, action_dim=action_dim
                )
                if name.startswith("action")
                else proprio.ProprioProjector(llm_dim=llm_dim, proprio_dim=proprio_dim)
            )
            module.to(dtype=torch.bfloat16).eval()
            saved = references["components"][name]
            records[name] = install_cpu_component(module, saved["checkpoint_pin"], saved, torch)
            del module
            gc.collect()
    if not torch.equal(rng, torch.get_rng_state()) or py_rng != random.getstate():
        raise ValueError("Owned CPU setup changed outer RNG")
    for path, pin in sources.items():
        if file_pin(path, REMOTE) != pin:
            raise ValueError("CPU component source/image changed during installation")
    return {
        "scope": "pinned class AST and actual Torch CPU component installation only",
        "constructor_dimensions": {
            "llm_dim": llm_dim,
            "action_dim": action_dim,
            "proprio_dim": proprio_dim,
        },
        "components": records,
        "source_pins": sources,
        "component_count": 2,
        "owned_cpu_setup_rng_restored": True,
        "cuda_initialized": torch.cuda.is_initialized(),
        "policy_forward_calls": 0,
        "gpu_launches": 0,
        "actual_production_initialize_executed": False,
        "original_upstream_loader_executed": False,
        "actual_vla_provider_validated": False,
        "checkpoint_consumption_verified": False,
        "gpu_installation_parity_verified": False,
        "native_backend_verified": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("Exclusive contained evidence output required")
    record = probe()
    with output.open("x") as sink:
        json.dump(record, sink, indent=2)
    print(json.dumps({name: row["matched_entries"] for name, row in record["components"].items()}))


if __name__ == "__main__":
    main()
