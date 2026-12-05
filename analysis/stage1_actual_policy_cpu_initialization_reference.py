"""Build the predeclared CPU initialization witness book from pinned records."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/home/satyam/Documents/AI.703")
REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
REMOTE_REPO = REMOTE / "repo"
UPSTREAM = (
    REMOTE / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b" / "src/openvla-oft"
)
ENV = REMOTE / "envs/micromamba/envs/openvla-oft-vla-cache"

INPUTS = {
    "manifest": REPO
    / "artifacts/remote/stage1-actual-runtime-manifest-20261014T1210Z/runtime_manifest.json",
    "preimport": REPO / "analysis/stage1_actual_runtime_manifest_preimport_pins_v2_20261014.json",
    "supplemental": REPO
    / "analysis/stage1_actual_runtime_manifest_supplemental_pins_v2_20261014.json",
    "weights": REPO / "analysis/stage1_actual_policy_weight_references_20261013.json",
    "requirements": REPO / "analysis/stage1_actual_policy_loader_requirements_20261013.json",
    "consumption": REPO / "analysis/stage1_actual_policy_consumption_reference_20261013.json",
    "contract": REPO / "analysis/stage1_baseline_prismatic_provider_contract_20261011.json",
    "tokenizer": REPO / "analysis/stage1_baseline_tokenizer_state_validated_actual_20261011.json",
    "tokenizer_state": (
        REPO
        / "artifacts/remote/baseline_full_policy_tokenizer_sources_20261011"
        / "tokenizer_native_reference.json"
    ),
    "backend": REPO
    / "artifacts/remote/stage1_actual_policy_backend_validation_20261012/validated.json",
    "prepared": REPO
    / "artifacts/remote/stage1-actual-policy-private-20261013T0810KST/preparation-status.json",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def runtime_paths(manifest):
    paths = set(manifest["generated_sources"])
    for value in manifest["classes"].values():
        paths.add(value["path"])
        for method in value["methods"].values():
            if "path" in method:
                paths.add(method["path"])
            paths.update(method.get("generated_sources", ()))
    paths.update(value["origin"]["path"] for value in manifest["wrappers"])
    paths.update(
        value["origin"]["path"] for value in manifest["globals"].values() if "origin" in value
    )
    paths.update(
        {
            str(REMOTE_REPO / "georeuse/experiments/baseline_prismatic_runtime.py"),
            str(REMOTE_REPO / "georeuse/experiments/baseline_runtime_graph.py"),
        }
    )
    if len(paths) != 35 or not paths <= manifest["sources"].keys():
        raise ValueError("Exact 35-file runtime subset is not derivable from the manifest")
    return {path: manifest["sources"][path]["sha256"] for path in sorted(paths)}


def setup_sources(preimport, supplemental):
    paths = {
        str(UPSTREAM / "experiments/robot/libero/run_libero_eval.py"),
        str(UPSTREAM / "experiments/robot/openvla_utils.py"),
        str(ENV / "lib/python3.10/site-packages/transformers/modeling_utils.py"),
        str(REMOTE_REPO / "analysis/stage1_baseline_input_audit.py"),
        str(REMOTE_REPO / "baselines/vla_cache/run_libero_baseline_timing.py"),
        str(REMOTE_REPO / "baselines/vla_cache/run_libero_private_baseline.py"),
        str(REMOTE_REPO / "georeuse/experiments/baseline_checkpoint_calls.py"),
        str(REMOTE_REPO / "georeuse/experiments/baseline_checkpoint_layout.py"),
        str(REMOTE_REPO / "georeuse/experiments/baseline_full_policy.py"),
        str(REMOTE_REPO / "georeuse/experiments/baseline_runtime_capture.py"),
    }
    available = {
        **preimport,
        **supplemental,
        str(
            REMOTE_REPO / "georeuse/experiments/baseline_checkpoint_layout.py"
        ): "4f79e866374d7a29f9eca826b1174d80b510bde605c2849be500ab743935dd9e",
    }
    missing = paths - available.keys()
    if missing:
        raise ValueError(f"Setup source pins are absent: {sorted(missing)}")
    return {path: available[path] for path in sorted(paths)}


def build():
    values = {name: read(path) for name, path in INPUTS.items()}
    manifest = values["manifest"]
    preimport = values["preimport"]["source_pins"]
    tokenizer_native = values["tokenizer"]["native_export_manifest_before_tokenizer_construction"]
    backend_native = values["backend"]["manifest"]
    expected = {path: row["sha256"] for path, row in manifest["sources"].items()}
    for record in (tokenizer_native["source_pins"], backend_native["source_pins"]):
        for path, digest in record.items():
            if path in expected and expected[path] != digest:
                raise ValueError(f"Conflicting full-policy source pin: {path}")
            expected[path] = digest
    consumption = values["consumption"]
    for role in consumption["installed_weights"].values():
        role["device"] = "cpu"
    model_root = UPSTREAM / "prismatic/extern/hf"
    model_sources = {
        "configuration_prismatic.py": {
            "path": str(model_root / "configuration_prismatic.py"),
            "sha256": "68cc5ae34f1b46af3168d8d479cb81bb776965653453fd904aa8eefb6c8f9f68",
            "bytes": 5865,
        },
        "modeling_prismatic.py": {
            "path": str(model_root / "modeling_prismatic.py"),
            "sha256": "58011d78a27a1b44a8729052b5fd8e06c4dec79fe531e3c91ef91538ccdc1e3a",
            "bytes": 49212,
        },
    }
    contract = copy.deepcopy(values["contract"]["contracts"]["full_inference"])
    initializer_path = str(UPSTREAM / "experiments/robot/libero/run_libero_eval.py")
    proprio_shape = values["weights"]["proprio"]["tensors"]["fc1.weight"]["shape"]
    if (
        contract["fields"]["proprio"]["proprio_dim"] != 7
        or proprio_shape != [4096, 8]
        or manifest["sources"][initializer_path]["sha256"]
        != "b265b241a608138ce09a4426312fe6eb32a6327af2c1b45377677c6723ec1cf8"
    ):
        raise ValueError(
            "Expected stale-width contract and both independent correction authorities"
        )
    contract["fields"]["proprio"]["proprio_dim"] = 8
    return {
        "schema": "stage1-actual-policy-cpu-initialization-reference-v1",
        "declared_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "one original private-policy CPU initialization and zero inference",
        "input_pins": {name: sha256(path) for name, path in INPUTS.items()},
        "runtime_manifest_sha256": sha256(INPUTS["manifest"]),
        "runtime_sources": runtime_paths(manifest),
        "expected_sources": dict(sorted(expected.items())),
        "expected_setup_sources": setup_sources(preimport, values["supplemental"]["source_pins"]),
        "contract": contract,
        "contract_correction": {
            "field": "fields.proprio.proprio_dim",
            "prior_value": 7,
            "corrected_value": 8,
            "initializer_source": {
                "path": initializer_path,
                "sha256": manifest["sources"][initializer_path]["sha256"],
                "pinned_call": "get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)",
            },
            "independent_weight_shape": {
                "reference_input_sha256": sha256(INPUTS["weights"]),
                "tensor": "fc1.weight",
                "shape": proprio_shape,
            },
            "candidate_policy_objects_observed": 0,
        },
        "weight_references": values["weights"],
        "loader_requirements": values["requirements"],
        "consumption_reference": consumption,
        "prepared": values["prepared"],
        "model_source_pins": model_sources,
        "tokenizer_native_reference": tokenizer_native,
        "tokenizer_state_reference": INPUTS["tokenizer_state"].read_text(),
        "backend_native_reference": backend_native,
        "backend_flags": values["backend"]["backend_flags"],
        "expected_config": {
            "model_family": "openvla",
            "use_vla_cache": False,
            "use_l1_regression": True,
            "use_diffusion": False,
            "use_film": False,
            "num_images_in_input": 2,
            "use_proprio": True,
            "load_in_8bit": False,
            "load_in_4bit": False,
            "task_suite_name": "libero_spatial",
            "use_wandb": False,
            "seed": 7,
        },
        "checkpoint": values["prepared"]["plan"]["checkpoint"],
        "device": "cpu",
        "initialize_calls": 1,
        "get_action_calls": 0,
        "inference_calls": 0,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(build(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with args.output.open("x") as stream:
        stream.write(payload)
    print(
        json.dumps(
            {"path": str(args.output), "sha256": hashlib.sha256(payload.encode()).hexdigest()}
        )
    )


if __name__ == "__main__":
    main()
