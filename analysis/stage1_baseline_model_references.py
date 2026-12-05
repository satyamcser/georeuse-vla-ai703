"""Independent main-policy BF16 CPU references; never initializes a policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from analysis.stage1_baseline_checkpoint_metadata import checked_file
from analysis.stage1_baseline_component_references import PLAN_SHA, stream_sha, tensor_sha
from analysis.stage1_baseline_input_audit import file_pin, identity

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/rhome/satyam/projects/georeuse-vla")


def shard_references(pin, metadata, safe_open, torch):
    before = checked_file(pin["path"], pin)
    rows = {}
    with Path(pin["path"]).open("rb") as source:
        if identity(os.fstat(source.fileno())) != identity(before):
            raise ValueError("Opened shard identity differs")
        if stream_sha(source) != pin["sha256"]:
            raise ValueError("Independent full shard hash differs before tensor reads")
        rng, py_rng = torch.get_rng_state().clone(), random.getstate()
        with safe_open(pin["path"], framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(metadata):
                raise ValueError("Independent shard key denominator differs")
            for name in sorted(metadata):
                row = metadata[name]
                value = handle.get_tensor(name)
                if (
                    row["dtype"] != "BF16"
                    or value.dtype is not torch.bfloat16
                    or (list(value.shape) != row["shape"])
                ):
                    raise ValueError("Independent shard dtype/shape differs")
                rows[name] = {
                    "shape": list(value.shape),
                    "dtype": "BF16",
                    "declared_bfloat16_bytes_sha256": tensor_sha(value, torch),
                    "bytes": value.numel() * value.element_size(),
                }
                del value
        if not torch.equal(rng, torch.get_rng_state()) or py_rng != random.getstate():
            raise ValueError("CPU shard observation changed RNG")
        if stream_sha(source) != pin["sha256"] or identity(os.fstat(source.fileno())) != identity(
            before
        ):
            raise ValueError("Shard content/identity changed during tensor reads")
    if identity(Path(pin["path"]).stat()) != identity(before):
        raise ValueError("Shard path identity changed")
    return rows


def probe():
    if ROOT != REMOTE / "repo" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Contained original remote CPU entry required")
    for name in ("TMPDIR", "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX"):
        if not Path(os.environ.get(name, "/")).resolve().is_relative_to(REMOTE):
            raise ValueError("Contained caches required before imports")
    plan_bytes = (ROOT / "analysis/stage1_baseline_checkpoint_copy_plan_20261010.json").read_bytes()
    if hashlib.sha256(plan_bytes).hexdigest() != PLAN_SHA:
        raise ValueError("Independent checkpoint plan changed")
    plan = json.loads(plan_bytes)
    delivery = json.loads(
        (ROOT / "analysis/stage1_full_policy_five_hour_plan_delivery_20261011.json").read_text()
    )
    name = "analysis/stage1_baseline_checkpoint_metadata_actual_20261011.json"
    raw = (ROOT / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != delivery["hashes"][name]["sha256"]:
        raise ValueError("Previous independent checkpoint metadata changed")
    metadata = json.loads(raw)
    component_name = "analysis/stage1_baseline_component_actual_20261011.json"
    component_bytes = (ROOT / component_name).read_bytes()
    if hashlib.sha256(component_bytes).hexdigest() != delivery["hashes"][component_name]["sha256"]:
        raise ValueError("Previous independent component library pins changed")
    components = json.loads(component_bytes)
    pins = {**metadata["library_sources"], **components["library_pins"]}
    for path, pin in pins.items():
        if file_pin(path, REMOTE) != pin:
            raise ValueError("Pinned library source/image changed before import")
    import torch
    from safetensors import safe_open

    native = sys.modules["safetensors._safetensors_rust"]
    if native.__dict__.get("safe_open") is not safe_open:
        raise ValueError("Actual native safetensors export differs")
    for module in ("safetensors", "safetensors._safetensors_rust", "torch", "torch._C"):
        if str(Path(sys.modules[module].__file__).resolve()) not in pins:
            raise ValueError("Actual loaded CPU source/image binding differs")
    if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
        raise ValueError("CUDA uninitialized and one CPU thread required")
    tensors, checked = {}, {}
    for shard in sorted(metadata["headers"]):
        selected = {k: v for k, v in metadata["tensors"].items() if v["shard"] == shard}
        rows = shard_references(plan["active_files"][shard], selected, safe_open, torch)
        if tensors.keys() & rows.keys():
            raise ValueError("Duplicate main-policy references")
        tensors.update(rows)
        checked[shard] = plan["active_files"][shard]
    if len(tensors) != metadata["tensor_count"]:
        raise ValueError("Independent main-policy denominator differs")
    for path, pin in pins.items():
        if file_pin(path, REMOTE) != pin:
            raise ValueError("Pinned library changed during tensor reads")
    return {
        "scope": "independent main-policy checkpoint BF16 CPU byte references",
        "tensor_count": len(tensors),
        "tensors": tensors,
        "bfloat16_bytes": sum(v["bytes"] for v in tensors.values()),
        "shard_pins": checked,
        "library_pins": pins,
        "full_shard_hashes_revalidated_before_after": True,
        "valid_within_reference_scope": True,
        "rng_unchanged": True,
        "model_initialized": False,
        "installed_policy_weights_verified": False,
        "checkpoint_consumption_verified": False,
        "gpu_initialized": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("New exclusive analysis output required")
    record = probe()
    with output.open("x") as sink:
        json.dump(record, sink, indent=2, allow_nan=False)
    print(json.dumps({"tensor_count": record["tensor_count"], "bytes": record["bfloat16_bytes"]}))


if __name__ == "__main__":
    main()
