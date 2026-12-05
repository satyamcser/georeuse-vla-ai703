"""Observe original Transformers dynamic-class reload identity without model creation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
UPSTREAM = (
    ROOT
    / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
)
EXPECTED = {
    "configuration_prismatic.py": (
        "68cc5ae34f1b46af3168d8d479cb81bb776965653453fd904aa8eefb6c8f9f68"
    ),
    "modeling_prismatic.py": "58011d78a27a1b44a8729052b5fd8e06c4dec79fe531e3c91ef91538ccdc1e3a",
    "processing_prismatic.py": "06563586bbc73d36501a14a231a3174904ede830d33174d0c625ece8e931ef1e",
}
LOADER_SHA256 = "0e108a285459932569a86623fbd764f1266abc31ead4a5b7ee9967507bd684d2"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(cls: type) -> dict:
    module = sys.modules[cls.__module__]
    exported = vars(module).get(cls.__qualname__)
    return {
        "module": cls.__module__,
        "qualname": cls.__qualname__,
        "class_id": id(cls),
        "module_id": id(module),
        "exported_class_id": None if not isinstance(exported, type) else id(exported),
        "exported_identity_matches": exported is cls,
        "module_hash": vars(module).get("__transformers_module_hash__"),
        "module_file": str(Path(module.__file__).resolve()),
        "module_file_sha256": sha256(Path(module.__file__).resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CUDA must be hidden")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Offline mode required")
    if not checkpoint.is_relative_to(ROOT / "runs") or not output.is_relative_to(ROOT / "runs"):
        raise ValueError("Contained checkpoint and output required")
    source_hashes = {name: sha256(checkpoint / name) for name in EXPECTED}
    if source_hashes != EXPECTED:
        raise ValueError("Exact independently pinned dynamic sources required")

    sys.path.insert(0, str(UPSTREAM))
    from transformers import dynamic_module_utils

    loader_path = Path(dynamic_module_utils.__file__).resolve()
    if sha256(loader_path) != LOADER_SHA256:
        raise ValueError("Pinned Transformers dynamic loader required")
    get_class = dynamic_module_utils.get_class_from_dynamic_module
    calls = (
        ("config", "configuration_prismatic.OpenVLAConfig"),
        ("model", "modeling_prismatic.OpenVLAForActionPrediction"),
        ("processor", "processing_prismatic.PrismaticProcessor"),
    )
    classes = {}
    observations = []
    for role, reference in calls:
        classes[role] = get_class(
            reference,
            checkpoint,
            local_files_only=True,
            force_download=False,
        )
        observations.append(
            {
                "after_call": role,
                "classes": {name: identity(cls) for name, cls in classes.items()},
            }
        )
    result = {
        "schema": "stage1-original-dynamic-class-reload-probe-v1",
        "scope": "original dynamic class loading only; zero model creation and zero weights",
        "checkpoint": str(checkpoint),
        "loader_path": str(loader_path),
        "loader_sha256": LOADER_SHA256,
        "source_hashes": source_hashes,
        "calls": [reference for _, reference in calls],
        "observations": observations,
        "model_export_identity_after_processor": observations[-1]["classes"]["model"][
            "exported_identity_matches"
        ],
        "model_created": False,
        "weight_files_read": 0,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "sha256": sha256(output)}))


if __name__ == "__main__":
    main()
