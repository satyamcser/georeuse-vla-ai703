"""Discover CPU export bindings only; never authorize inference from discovery."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path


def discover():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU probe requires explicitly hidden CUDA devices")

    import torch
    import torch.nn.functional as functional

    from georeuse.experiments.baseline_native_bindings import (
        capture_native_bindings,
        native_binding_manifest,
    )
    from georeuse.experiments.baseline_runtime_capture import callable_source_pins

    python_rng = random.getstate()
    torch_rng = torch.random.get_rng_state()
    initialized = torch.cuda.is_initialized()
    if initialized:
        raise ValueError("CPU native probe must not have an initialized CUDA context")
    bindings = {
        "math-sin": (math, "sin", math, ("sin",)),
        "torch-linear": (functional, "linear", torch._C, ("_nn", "linear")),
        "torch-sdpa": (
            functional,
            "scaled_dot_product_attention",
            torch._C,
            ("_nn", "scaled_dot_product_attention"),
        ),
    }
    manifest = native_binding_manifest(bindings)
    witness = capture_native_bindings(bindings, enabled=True, expected=manifest)
    try:
        validated = witness.validate()
    finally:
        witness.close()
    unchanged = random.getstate() == python_rng and torch.equal(
        torch_rng, torch.random.get_rng_state()
    )
    record = {
        "scope": "CPU export/file association discovery, no native operator invocation",
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "manifest": validated,
        "observer": witness.summary(),
        "probe_source_pins": callable_source_pins(discover),
        "rng_unchanged": unchanged,
        "cuda_initialized_before": initialized,
        "cuda_initialized_after": torch.cuda.is_initialized(),
        "gpu_launches": 0,
        "model_inference_calls": 0,
        "independently_predeclared_runtime_reference": False,
        "mapped_image_memory_verified": False,
        "transitive_native_dependencies_verified": False,
        "actual_vla_provider_verified": False,
        "checkpoint_consumption_verified": False,
        "stage1_exit_certified": False,
    }
    if not unchanged or record["cuda_initialized_after"]:
        raise ValueError("CPU probe noninterference check failed")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "analysis"
    output = args.output.resolve()
    if not output.is_relative_to(root) or output.exists():
        raise ValueError("New exclusive project/analysis output required")
    record = discover()
    with output.open("x") as sink:
        json.dump(record, sink, indent=2)
    print(json.dumps({"roles": len(record["manifest"]["roles"]), "output": str(output)}))


if __name__ == "__main__":
    main()
