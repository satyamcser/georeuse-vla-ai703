"""Capture then independently validate the complete policy backend CPU reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
ROOT = Path(__file__).resolve().parents[1]
LIMIT = 16 * 1024 * 1024


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_json(path: Path, expected: str | None = None) -> dict:
    path = path.resolve()
    if not path.is_relative_to(REMOTE) or path.stat().st_size > LIMIT:
        raise ValueError("Canonical bounded project input required")
    before = path.stat()
    if expected is not None and digest(path) != expected:
        raise ValueError("Pinned input digest mismatch")
    data = json.loads(path.read_text())
    after = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, name) != getattr(after, name) for name in fields):
        raise ValueError("Input changed during bounded read")
    return data


def configure(job: Path) -> None:
    if ROOT != REMOTE / "repo" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Contained remote CPU entry required")
    if any(name.split(".")[0] in {"torch", "numpy"} for name in sys.modules):
        raise ValueError("Containment must precede heavy imports")
    job = job.resolve()
    if job.parent != REMOTE / "runs" or job.exists():
        raise ValueError("New exclusive direct project runroot required")
    job.mkdir()
    for name, suffix in {
        "TMPDIR": "tmp",
        "PYTHONPYCACHEPREFIX": "pycache",
        "XDG_CACHE_HOME": "cache",
        "XDG_CONFIG_HOME": "config",
        "HF_HOME": "hf",
        "TRANSFORMERS_CACHE": "hf/transformers",
        "MPLCONFIGDIR": "matplotlib",
        "TORCH_HOME": "torch",
    }.items():
        path = job / suffix
        path.mkdir(parents=True)
        os.environ[name] = str(path)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_MODE"] = "disabled"
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]
    sys.dont_write_bytecode = True
    tempfile.tempdir = os.environ["TMPDIR"]


def run(intent: dict, reference: dict | None) -> dict:
    for filename, expected in intent["source_pins"].items():
        path = Path(filename)
        if path.resolve() != path or not path.is_relative_to(REMOTE) or digest(path) != expected:
            raise ValueError("Predeclared source changed before imports")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch

    from georeuse.experiments.baseline_full_policy import BACKEND_GETTERS, backend_bindings
    from georeuse.experiments.baseline_native_bindings import (
        NativeBindingWitness,
        native_binding_manifest,
    )

    if tuple(intent["backend_getters"]) != BACKEND_GETTERS or torch.cuda.is_initialized():
        raise ValueError("Declared backend contract or CPU state differs")
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state().clone()
    bindings = backend_bindings(torch)
    flags = {name: torch._C.__dict__[name]() for name in BACKEND_GETTERS}
    if set(bindings) != set(intent["backend_roles"]) or any(
        type(value) is not bool for value in flags.values()
    ):
        raise ValueError("Complete backend role/flag set required")
    discovered = native_binding_manifest(bindings)
    witness = None
    if reference is not None:
        if reference.get("manifest") != discovered or reference.get("backend_flags") != flags:
            raise ValueError("Independently pinned backend reference mismatch")
        witness = NativeBindingWitness(bindings, reference["manifest"])
        try:
            if witness.validate() != reference["manifest"]:
                raise ValueError("Repeated backend validation mismatch")
        finally:
            witness.close()
    unchanged = random.getstate() == python_rng and torch.equal(torch_rng, torch.get_rng_state())
    result = {
        "schema": "georeuse-stage1-actual-policy-backend-reference-v1",
        "scope": "complete policy backend export/flag CPU binding; not policy/backend execution",
        "manifest": discovered,
        "backend_flags": flags,
        "backend_roles": sorted(bindings),
        "independent_reference_validated": reference is not None,
        "witness": None if witness is None else witness.summary(),
        "rng_unchanged": unchanged,
        "cuda_initialized_before_observation": False,
        "cuda_initialized_after_observation": torch.cuda.is_initialized(),
        "gpu_launches": 0,
        "model_initializations": 0,
        "model_inference_calls": 0,
        "actual_policy_association_verified": False,
        "checkpoint_consumption_verified": False,
        "stage1_exit_certified": False,
    }
    if not unchanged or result["cuda_initialized_after_observation"]:
        raise ValueError("Backend observation changed RNG/CUDA state")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intent", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-sha256")
    args = parser.parse_args()
    if (args.reference is None) != (args.reference_sha256 is None):
        raise ValueError("Reference path and digest must be supplied together")
    intent = read_json(args.intent)
    configure(args.job)
    reference = (
        None
        if args.reference is None
        else read_json(args.reference, args.reference_sha256)
    )
    result = run(intent, reference)
    output = args.job.resolve() / ("validated.json" if reference is not None else "candidate.json")
    with output.open("x") as sink:
        json.dump(result, sink, indent=2)
    print(json.dumps({"output": str(output), "roles": len(result["backend_roles"])}))


if __name__ == "__main__":
    main()
