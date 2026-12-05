"""Opt-in CPU references for trusted pinned component weights, not live consumption."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import stat
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

from analysis.stage1_baseline_input_audit import file_pin, identity

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
MAX_BYTES = 400 * 1024 * 1024
CHUNK = 8 * 1024 * 1024
COMPONENTS = ("action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt")
PLAN_SHA = "e3944001e6169c7634736266d841877e1cb0272d65de50ef90af95204d1b6ae3"


def archive_contract(source):
    """Reject JIT dispatch and expanded archives before the trusted Torch reader."""
    source.seek(0)
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        names = [entry.filename for entry in members]
        if not 1 <= len(names) <= 1024 or len(names) != len(set(names)):
            raise ValueError("Bounded unique checkpoint archive members required")
        prefixes = {name.split("/", 1)[0] for name in names}
        if (
            len(prefixes) != 1
            or prefixes & {"", ".", ".."}
            or any("/" not in name for name in names)
        ):
            raise ValueError("One checkpoint archive prefix required")
        tails = [name.split("/", 1)[1] for name in names]
        fixed = {
            "data.pkl",
            "version",
            "byteorder",
            ".data/serialization_id",
            ".format_version",
            ".storage_alignment",
        }
        if "data.pkl" not in tails or "version" not in tails:
            raise ValueError("Explicit state-dictionary archive required")
        for entry, tail in zip(members, tails, strict=True):
            if (
                (
                    tail not in fixed
                    and not (tail.startswith("data/") and tail[5:].isascii() and tail[5:].isdigit())
                )
                or entry.compress_type != zipfile.ZIP_STORED
                or entry.flag_bits & 1
            ):
                raise ValueError("Unsupported member/compression; TorchScript dispatch rejected")
            if entry.file_size < 0 or (tail in fixed and entry.file_size > 2 * 1024 * 1024):
                raise ValueError("Bounded checkpoint metadata required")
        expanded = sum(entry.file_size for entry in members)
        if expanded > MAX_BYTES:
            raise ValueError("Expanded checkpoint exceeds CPU byte budget")
    source.seek(0)
    return {"members": len(members), "expanded_bytes": expanded, "torchscript": False}


def stream_sha(source):
    source.seek(0)
    digest = hashlib.sha256()
    while chunk := source.read(CHUNK):
        digest.update(chunk)
    source.seek(0)
    return digest.hexdigest()


def tensor_sha(tensor, torch):
    if type(tensor) is not torch.Tensor or tensor.device.type != "cpu":
        raise ValueError("Exact CPU tensors required")
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError("Dense contiguous checkpoint tensors required")
    if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("Explicit supported floating checkpoint dtype required")
    if tensor.ndim > 16 or tensor.numel() * tensor.element_size() > MAX_BYTES:
        raise ValueError("Bounded checkpoint tensor required")
    view = memoryview(tensor.detach().reshape(-1).view(torch.uint8).numpy())
    digest = hashlib.sha256()
    for offset in range(0, len(view), CHUNK):
        digest.update(view[offset : offset + CHUNK])
    return digest.hexdigest()


def state_references(state, torch):
    if type(state) not in (dict, OrderedDict) or not 1 <= len(state) <= 512:
        raise ValueError("Bounded plain state dictionary required")
    rows, total = {}, 0
    for original_name, tensor in state.items():
        if type(original_name) is not str or not original_name or len(original_name) > 4096:
            raise ValueError("Explicit checkpoint tensor name required")
        name = original_name[7:] if original_name.startswith("module.") else original_name
        if not name or name in rows:
            raise ValueError("DDP prefix removal collision or empty name")
        raw_sha = tensor_sha(tensor, torch)
        total += tensor.numel() * tensor.element_size()
        if total > MAX_BYTES:
            raise ValueError("Total tensor bytes exceed CPU budget")
        before = (tensor._version, tensor.dtype, tuple(tensor.shape), tensor.data_ptr())
        cast = tensor.detach().to(dtype=torch.bfloat16)
        cast_sha = tensor_sha(cast, torch)
        rows[name] = {
            "raw_name": original_name,
            "shape": list(tensor.shape),
            "raw_dtype": str(tensor.dtype),
            "raw_contiguous_bytes_sha256": raw_sha,
            "declared_cpu_bfloat16_bytes_sha256": cast_sha,
            "raw_bytes": tensor.numel() * tensor.element_size(),
            "nonfinite_elements": int((~torch.isfinite(tensor)).sum().item()),
        }
        if before != (tensor._version, tensor.dtype, tuple(tensor.shape), tensor.data_ptr()):
            raise ValueError("Original checkpoint tensor changed during CPU reference")
    return {"tensor_count": len(rows), "raw_tensor_bytes": total, "tensors": rows}


def component_reference(pin, root, torch):
    root, path = Path(root).resolve(), Path(pin["path"])
    if (
        not path.is_absolute()
        or not path.is_relative_to(root)
        or ".." in path.parts
        or any(p.is_symlink() for p in (path, *path.parents))
        or type(pin["bytes"]) is not int
        or not 1 <= pin["bytes"] <= MAX_BYTES
    ):
        raise ValueError("Contained nonsymlink bounded checkpoint required")
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size != pin["bytes"]:
        raise ValueError("Checkpoint type/size differs from independent pin")
    with path.open("rb") as source:
        if identity(os.fstat(source.fileno())) != identity(before):
            raise ValueError("Opened checkpoint identity changed")
        if stream_sha(source) != pin["sha256"]:
            raise ValueError("Trusted checkpoint hash differs before deserialization")
        archive = archive_contract(source)
        rng, py_rng = torch.get_rng_state().clone(), random.getstate()
        state = torch.load(source, map_location="cpu", weights_only=True)
        rows = state_references(state, torch)
        if not torch.equal(rng, torch.get_rng_state()) or py_rng != random.getstate():
            raise ValueError("CPU checkpoint reader changed RNG state")
        if stream_sha(source) != pin["sha256"] or identity(os.fstat(source.fileno())) != identity(
            before
        ):
            raise ValueError("Checkpoint content/identity changed during reference")
    if identity(path.stat()) != identity(before):
        raise ValueError("Checkpoint path changed during reference")
    return {"checkpoint_pin": pin, "archive": archive, "rng_unchanged": True, **rows}


def inspect_components(plan, library_pins):
    if ROOT != REMOTE / "repo" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Original contained remote CPU entry required")
    for name in ("TMPDIR", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME"):
        if not Path(os.environ.get(name, "/")).resolve().is_relative_to(REMOTE):
            raise ValueError("Contained CPU cache/import paths required")
    if len(library_pins) != 4:
        raise ValueError("Four independently discovered loader source/image pins required")
    for path, pin in library_pins.items():
        if file_pin(path, REMOTE) != pin:
            raise ValueError("Loader source/image changed before import")
    import torch

    expected = {
        "torch": "torch/__init__.py",
        "torch.serialization": "torch/serialization.py",
        "torch._weights_only_unpickler": "torch/_weights_only_unpickler.py",
        "torch._C": "torch/_C.cpython-310-x86_64-linux-gnu.so",
    }
    for module, suffix in expected.items():
        loaded = Path(sys.modules[module].__file__).resolve()
        if str(loaded) not in library_pins or not str(loaded).endswith(suffix):
            raise ValueError("Actual loaded Torch module/source binding differs")
    if (
        torch.load is not sys.modules["torch.serialization"].load
        or Path(torch.load.__code__.co_filename).resolve()
        != Path(sys.modules["torch.serialization"].__file__).resolve()
        or torch.cuda.is_initialized()
        or torch.get_num_threads() != 1
    ):
        raise ValueError("Actual CPU loader/export/thread binding differs")
    records = {}
    for name in COMPONENTS:
        records[name] = component_reference(plan["active_files"][name], REMOTE, torch)
    for path, pin in library_pins.items():
        if file_pin(path, REMOTE) != pin:
            raise ValueError("Loader source/image changed during CPU reference")
    return {
        "scope": "trusted original action/proprio checkpoint CPU byte references only",
        "torch_version": torch.__version__,
        "library_pins": library_pins,
        "components": records,
        "component_count": len(records),
        "cuda_initialized": torch.cuda.is_initialized(),
        "model_initialized": False,
        "installed_weight_state_verified": False,
        "checkpoint_consumption_verified": False,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
        "cast_scope": "declared CPU BF16 conversion only, not GPU installation parity",
        "excluded": [name for name in plan["active_files"] if name not in COMPONENTS],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("Exclusive contained evidence output required")
    plan_bytes = (ROOT / "analysis/stage1_baseline_checkpoint_copy_plan_20261010.json").read_bytes()
    if hashlib.sha256(plan_bytes).hexdigest() != PLAN_SHA:
        raise ValueError("Independent checkpoint manifest content changed")
    plan = json.loads(plan_bytes)
    pins = json.loads(
        (ROOT / "analysis/stage1_baseline_component_runtime_discovery_20261011.json").read_text()
    )
    record = inspect_components(plan, pins)
    with output.open("x") as sink:
        json.dump(record, sink, indent=2)
    print(json.dumps({name: row["tensor_count"] for name, row in record["components"].items()}))


if __name__ == "__main__":
    main()
