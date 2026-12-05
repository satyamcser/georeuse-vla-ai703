"""Pinned actual checkpoint/tokenizer CPU connection, never initializes a policy."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import sys
from pathlib import Path

from analysis.stage1_baseline_component_references import PLAN_SHA
from analysis.stage1_baseline_input_audit import file_pin
from georeuse.experiments.baseline_native_bindings import native_binding_manifest
from georeuse.experiments.baseline_tokenizer_state import capture_tokenizer_state, state_digest

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/rhome/satyam/projects/georeuse-vla")


def probe(manifest_sha, native_reference_manifest_sha=None):
    if ROOT != REMOTE / "repo" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Contained original remote CPU entry required")
    for name in (
        "TMPDIR",
        "PYTHONPYCACHEPREFIX",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "LIBERO_CONFIG_PATH",
    ):
        if not Path(os.environ.get(name, "/")).resolve().is_relative_to(REMOTE):
            raise ValueError("Contained paths required BEFORE imports")
    data = (ROOT / "analysis/stage1_full_policy_tokenizer_sources_20261011.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest_sha:
        raise ValueError("Independent tokenizer source/input manifest changed")
    inspected = json.loads(data)
    python_sources = json.loads(
        (ROOT / "analysis/stage1_baseline_prismatic_provider_sources_20261011.json").read_text()
    )["files"]
    pins = dict(inspected["files"])
    for path, pin in python_sources.items():
        if path.endswith(
            (
                "/tokenizers/__init__.py",
                "/tokenization_utils_fast.py",
                "/tokenization_utils_base.py",
                "/tokenization_llama_fast.py",
            )
        ):
            pins[path] = pin
    for path, pin in pins.items():
        actual = file_pin(path, REMOTE)
        if actual["bytes"] != pin["bytes"] or actual["sha256"] != pin["sha256"]:
            raise ValueError("Actual tokenizer source/input differs before imports")
    raw_plan = (ROOT / "analysis/stage1_baseline_checkpoint_copy_plan_20261010.json").read_bytes()
    if hashlib.sha256(raw_plan).hexdigest() != PLAN_SHA:
        raise ValueError("Independent checkpoint plan changed")
    plan = json.loads(raw_plan)
    checkpoint = Path(plan["source"])
    raw_reference = (checkpoint / "tokenizer.json").read_text()
    config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    roundtrip_bytes = (
        ROOT / "analysis/stage1_full_policy_tokenizer_roundtrip_20261011.json"
    ).read_bytes()
    if hashlib.sha256(roundtrip_bytes).hexdigest() != native_reference_manifest_sha:
        raise ValueError("Independent native reference manifest changed")
    roundtrip = json.loads(roundtrip_bytes)
    for path, pin in roundtrip["pins"].items():
        if path not in pins or pins[path]["sha256"] != pin["sha256"]:
            raise ValueError("Independent native reference input/image binding differs")
    reference_pin = roundtrip["generated_independent_native_reference"]
    reference_path = ROOT / reference_pin["path"]
    actual_pin = file_pin(reference_path, ROOT)
    if (
        actual_pin["sha256"] != reference_pin["sha256"]
        or actual_pin["bytes"] != reference_pin["bytes"]
        or reference_pin["actual_HF_candidate_observation_used"] is not False
        or roundtrip["native_roundtrip_stable"] is not True
        or roundtrip["changed_sections"] != ["model"]
        or roundtrip["changed_model_fields"] != ["merges"]
        or state_digest(raw_reference) != roundtrip["raw_canonical_sha256"]
    ):
        raise ValueError("Independent native reference provenance differs")
    reference = reference_path.read_text()
    if state_digest(reference) != reference_pin["canonical_sha256"]:
        raise ValueError("Independent complete native reference state differs")

    import tokenizers
    import torch
    from transformers import LlamaTokenizerFast

    if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
        raise ValueError("One CPU thread and uninitialized CUDA required")
    if tokenizers.__version__ != roundtrip["native_version"]:
        raise ValueError("Independent native reference parser version differs")
    cls_path = str(Path(inspect.getsourcefile(LlamaTokenizerFast)).resolve())
    native = sys.modules["tokenizers.tokenizers"]
    for module in (tokenizers, native):
        if str(Path(module.__file__).resolve()) not in pins:
            raise ValueError("Actual loaded tokenizer module/image outside pinned set")
    if cls_path not in pins:
        raise ValueError("Actual Llama tokenizer class outside pinned source set")
    bindings = {"tokenizer": (tokenizers, "Tokenizer", native, ("Tokenizer",))}
    expected_native = native_binding_manifest(bindings)
    witness = capture_tokenizer_state(bindings, expected_native, reference, enabled=True)
    # A separate actual tokenizer object, not original full-policy/AutoProcessor initialization.
    tokenizer = LlamaTokenizerFast.from_pretrained(str(checkpoint), local_files_only=True)
    declared = {
        "legacy": config["legacy"],
        "_add_bos_token": config["add_bos_token"],
        "_add_eos_token": config["add_eos_token"],
        "model_max_length": config["model_max_length"],
        "padding_side": config["padding_side"],
        "use_default_system_prompt": config["use_default_system_prompt"],
    }
    if any(
        type(vars(tokenizer).get(k)) is not type(v) or vars(tokenizer).get(k) != v
        for k, v in declared.items()
    ):
        raise ValueError("Actual tokenizer flags differ from independent checkpoint config")
    py_rng, torch_rng = random.getstate(), torch.get_rng_state().clone()
    try:
        sources = witness.read(tokenizer)
        if witness.read(tokenizer) != sources:
            raise ValueError("Tokenizer observation source set changed")
    finally:
        witness.close()
    if random.getstate() != py_rng or not torch.equal(torch.get_rng_state(), torch_rng):
        raise ValueError("Actual tokenizer observation changed RNG")
    for path, pin in pins.items():
        actual = file_pin(path, REMOTE)
        if actual["bytes"] != pin["bytes"] or actual["sha256"] != pin["sha256"]:
            raise ValueError("Tokenizer source/input changed during observation")
    return {
        "scope": "actual LlamaTokenizerFast/checkpoint CPU state association only",
        "class_source": cls_path,
        "checkpoint": str(checkpoint),
        "declared_flags": declared,
        "reference_contract": "complete native state independently parsed from pinned input",
        "raw_legacy_schema_equality_claim": False,
        "independent_native_reference_pin": reference_pin,
        "initial_raw_schema_gate_failure_preserved": True,
        "source_input_pins": pins,
        "runtime_source_pins": sources,
        "native_export_manifest_before_tokenizer_construction": expected_native,
        "native_manifest_is_cpu_discovery_not_independent_launch_authority": True,
        "observation": witness.summary(),
        "rng_unchanged_during_observation": True,
        "encoding_calls": 0,
        "model_initialized": False,
        "actual_auto_processor_initialized": False,
        "gpu_initialized": False,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest-sha", required=True)
    parser.add_argument("--native-reference-manifest-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("New exclusive project analysis output required")
    record = probe(args.source_manifest_sha, args.native_reference_manifest_sha)
    with output.open("x") as sink:
        json.dump(record, sink, indent=2)
    print(
        json.dumps({"tokenizer_state_verified": record["observation"]["tokenizer_state_verified"]})
    )


if __name__ == "__main__":
    main()
