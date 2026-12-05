"""CPU-only shard metadata association, not tensor consumption certification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

from analysis.stage1_baseline_input_audit import file_pin, identity

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
SITE = REMOTE / "envs/micromamba/envs/openvla-oft-vla-cache/lib/python3.10/site-packages"
LIBRARY_PINS = {
    str(
        SITE / "safetensors/__init__.py"
    ): "92c988289b8c225a92f25e487ad5d7a1eb7e326eec0fedfc6b75e6f04d85e32f",
    str(
        SITE / "safetensors/_safetensors_rust.abi3.so"
    ): "e6f17a9e9846bc2bc4ad94cc5431746b59785de3d2681ef2666e8890ae192dfb",
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate metadata/index JSON key")
        result[key] = value
    return result


def associations(index, shards):
    """Pure bounded index/name/shape binding; no array construction."""
    if type(index) is not dict or type(index.get("weight_map")) is not dict:
        raise ValueError("Explicit checkpoint weight map required")
    mapping = index["weight_map"]
    if not mapping or len(mapping) > 10000 or type(shards) is not dict:
        raise ValueError("Nonempty bounded shard association required")
    if any(
        type(key) is not str
        or not key
        or len(key) > 4096
        or type(name) is not str
        or Path(name).name != name
        or not name.endswith(".safetensors")
        for key, name in mapping.items()
    ):
        raise ValueError("Unsupported checkpoint tensor/shard names")
    if set(mapping.values()) != set(shards):
        raise ValueError("Missing or extra shard denominator")
    actual = {}
    for name, tensors in shards.items():
        if type(tensors) is not dict or not tensors or len(tensors) > 10000:
            raise ValueError("Unsupported tensor metadata denominator")
        for key, value in tensors.items():
            if key in actual or key not in mapping or mapping[key] != name:
                raise ValueError("Duplicate/extra/misassigned checkpoint tensor")
            if type(value) is not dict or set(value) != {"shape", "dtype"}:
                raise ValueError("Explicit shape/dtype metadata required")
            shape, dtype = value["shape"], value["dtype"]
            if (
                type(shape) is not list
                or len(shape) > 16
                or any(type(v) is not int or not 0 <= v <= 1000000000 for v in shape)
                or type(dtype) is not str
                or not dtype
                or len(dtype) > 64
            ):
                raise ValueError("Unsupported bounded shape/dtype metadata")
            actual[key] = {"shard": name, "shape": list(shape), "dtype": dtype}
    if set(actual) != set(mapping):
        raise ValueError("Missing indexed checkpoint tensor")
    return {key: actual[key] for key in sorted(actual)}


def checked_file(path, pin):
    path = Path(path)
    if not path.is_absolute() or not path.is_relative_to(REMOTE):
        raise ValueError("Authorized absolute checkpoint path required")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlink checkpoint/library path rejected")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != pin["bytes"]:
        raise ValueError("Checkpoint size/type changed from prior manifest")
    return info


def inspect_metadata(plan):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or ROOT != REMOTE / "repo":
        raise ValueError("Contained original remote CPU environment required")
    for key in ("TMPDIR", "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX"):
        if not Path(os.environ.get(key, "/")).resolve().is_relative_to(REMOTE):
            raise ValueError("CPU import/cache paths must be contained")
    library_sources = {}
    for name, digest in LIBRARY_PINS.items():
        pin = file_pin(name, REMOTE)
        if pin["sha256"] != digest:
            raise ValueError("Pinned safetensors source/image changed before import")
        library_sources[name] = pin
    from safetensors import safe_open

    native = sys.modules["safetensors._safetensors_rust"]
    if native.__dict__.get("safe_open") is not safe_open or Path(native.__file__).resolve() != Path(
        next(n for n in LIBRARY_PINS if n.endswith(".so"))
    ):
        raise ValueError("Actual native export/image binding differs")
    active = plan["active_files"]
    pin = active["model.safetensors.index.json"]
    before_index = checked_file(pin["path"], pin)
    if pin["bytes"] > 2 * 1024 * 1024:
        raise ValueError("Bounded checkpoint index required")
    raw = Path(pin["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("Independent index hash changed")
    index = json.loads(raw, object_pairs_hook=unique_object)
    if type(index.get("weight_map")) is not dict:
        raise ValueError("Checkpoint index lacks weight_map")
    shard_names = set(index["weight_map"].values())
    if shard_names != {
        name for name in active if name.startswith("model-") and name.endswith(".safetensors")
    }:
        raise ValueError("Prior four-shard/index denominator differs")
    shards, headers = {}, {}
    for name in sorted(shard_names):
        pin = active[name]
        path = Path(pin["path"])
        before = checked_file(path, pin)
        with path.open("rb") as source:
            prefix = source.read(8)
            size = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or not 2 <= size <= 8 * 1024 * 1024 or size + 8 > pin["bytes"]:
                raise ValueError("Bounded safetensors header required")
            header = source.read(size)
        if len(header) != size:
            raise ValueError("Truncated safetensors header")
        data = json.loads(header, object_pairs_hook=unique_object)
        tensors = {}
        # Rust validates the file format; only keys and slice shapes are requested.
        with safe_open(str(path), framework="np", device="cpu") as handle:
            keys = handle.keys()
            if set(keys) != set(data) - {"__metadata__"}:
                raise ValueError("Native/JSON header tensor names differ")
            for key in keys:
                shape = handle.get_slice(key).get_shape()
                if shape != data[key]["shape"]:
                    raise ValueError("Native/JSON header tensor shapes differ")
                tensors[key] = {"shape": shape, "dtype": data[key]["dtype"]}
        if identity(before) != identity(path.stat()):
            raise ValueError("Checkpoint file changed during metadata observation")
        shards[name] = tensors
        headers[name] = {
            "path": str(path),
            "header_bytes": size,
            "prefix_header_sha256": hashlib.sha256(prefix + header).hexdigest(),
            "file_identity": list(identity(before)),
            "file_bytes": pin["bytes"],
            "historical_payload_sha256": pin["sha256"],
            "payload_hash_revalidated": False,
        }
    tensors = associations(index, shards)
    if identity(before_index) != identity(
        Path(active["model.safetensors.index.json"]["path"]).stat()
    ):
        raise ValueError("Index changed during metadata observation")
    for name, expected in library_sources.items():
        if file_pin(name, REMOTE) != expected:
            raise ValueError("Native source/image changed during metadata observation")
    return {
        "scope": "four model safetensors shards/index metadata only",
        "index_pin": active["model.safetensors.index.json"],
        "headers": headers,
        "library_sources": library_sources,
        "tensor_count": len(tensors),
        "tensors": tensors,
        "valid_within_metadata_scope": True,
        "torch_imported": "torch" in sys.modules,
        "payload_hashes_revalidated": False,
        "tensor_payloads_requested": 0,
        "model_initialized": False,
        "installed_weight_state_verified": False,
        "checkpoint_consumption_verified": False,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
        "excluded": [
            name
            for name in active
            if name not in shard_names and name != "model.safetensors.index.json"
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("Exclusive contained evidence output required")
    plan = json.loads(
        (ROOT / "analysis/stage1_baseline_checkpoint_copy_plan_20261010.json").read_text()
    )
    record = inspect_metadata(plan)
    with output.open("x") as sink:
        json.dump(record, sink, indent=2)
    print(json.dumps({"tensor_count": record["tensor_count"], "shards": len(record["headers"])}))


if __name__ == "__main__":
    main()
