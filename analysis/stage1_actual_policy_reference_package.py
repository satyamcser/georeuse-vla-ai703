"""Derive pre-load private-policy books from pinned independent references."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from georeuse.experiments.baseline_checkpoint_layout import checkpoint_plan

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
INPUTS = {
    "plan": (
        "analysis/stage1_baseline_checkpoint_copy_plan_20261010.json",
        "e3944001e6169c7634736266d841877e1cb0272d65de50ef90af95204d1b6ae3",
    ),
    "model": (
        "analysis/stage1_baseline_model_actual_references_20261011.json",
        "44e4ea14e470d6917a72cd78192f9b6c758fbad0531e0422669475880052f701",
    ),
    "components": (
        "analysis/stage1_baseline_component_actual_20261011.json",
        "061d9fec302e8b7b11d53c0d66beb42a0a41de39e3d6c1a1964d9c529e1b6f3e",
    ),
}
COMPONENT_ROLES = {
    "head": "action_head--150000_checkpoint.pt",
    "proprio": "proprio_projector--150000_checkpoint.pt",
}


def load_inputs(root=ROOT):
    records = {}
    for role, (name, expected) in INPUTS.items():
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Pinned independent input changed: {role}")
        records[role] = json.loads(raw)
    return records


def weight_role(rows):
    if type(rows) is not dict or not rows:
        raise ValueError("Nonempty independent weight denominator required")
    result, total = {}, 0
    for name, row in rows.items():
        shape = row.get("shape") if type(row) is dict else None
        digest_fields = (
            {
                key: row[key]
                for key in (
                    "declared_bfloat16_bytes_sha256",
                    "declared_cpu_bfloat16_bytes_sha256",
                )
                if key in row
            }
            if type(row) is dict
            else {}
        )
        digest = next(iter(digest_fields.values()), None)
        if (
            type(name) is not str
            or not name
            or type(shape) is not list
            or len(shape) > 16
            or any(type(value) is not int or value < 0 for value in shape)
            or len(digest_fields) != 1
            or type(digest) is not str
            or len(digest) != 64
            or any(value not in "0123456789abcdef" for value in digest)
        ):
            raise ValueError("Malformed independent BF16 weight row")
        total += 2 * math.prod(shape)
        result[name] = {
            "shape": list(shape),
            "declared_bfloat16_bytes_sha256": digest,
        }
    return {"tensors": result}, {
        "matched_entries": len(result),
        "bfloat16_bytes": total,
        "device": "cuda:0",
    }


def build(records, staging_root):
    old, model, components = (records[name] for name in ("plan", "model", "components"))
    plan = checkpoint_plan(old["source"], old["source_files"], staging_root, old["root"])
    if plan["copy_bytes"] != 15_939_159_399:
        raise ValueError("Active private-copy byte denominator changed")
    if (
        model.get("valid_within_reference_scope") is not True
        or model.get("tensor_count") != len(model.get("tensors", {}))
        or set(components.get("components", {})) != set(COMPONENT_ROLES.values())
    ):
        raise ValueError("Independent model/component references are incomplete")
    weights, installed = {}, {}
    weights["model"], installed["model"] = weight_role(model["tensors"])
    if installed["model"]["matched_entries"] != model["tensor_count"] or installed["model"][
        "bfloat16_bytes"
    ] != model.get("bfloat16_bytes"):
        raise ValueError("Main-model independent denominator changed")
    for role, name in COMPONENT_ROLES.items():
        record = components["components"][name]
        weights[role], installed[role] = weight_role(record.get("tensors"))
        if installed[role]["matched_entries"] != record.get("tensor_count"):
            raise ValueError("Component independent entry denominator changed")
    checkpoint = Path(plan["checkpoint"])
    model_paths = {str(checkpoint / name): [1, 1] for name in sorted(model.get("shard_pins", {}))}
    component_paths = {str(checkpoint / name): [1, 1] for name in COMPONENT_ROLES.values()}
    requirements = {"model": model_paths, "components": component_paths}
    consumption = {
        "schema": "georeuse-checkpoint-consumption-reference-v1",
        "loader_counts": {
            role: {path: bounds[0] for path, bounds in paths.items()}
            for role, paths in requirements.items()
        },
        "installed_weights": installed,
    }
    return plan, requirements, consumption, weights


def write_json(path, value):
    path = path.resolve()
    if not path.is_relative_to(ROOT / "analysis") or path.exists():
        raise ValueError("New exclusive contained analysis output required")
    with path.open("x") as sink:
        json.dump(value, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-root", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--consumption", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    staging = Path(args.staging_root)
    if staging.exists() or staging.parent != REMOTE / "runs":
        raise ValueError("New unique direct remote staging root required")
    outputs = dict(
        zip(
            ("plan", "requirements", "consumption", "weights"),
            build(load_inputs(), args.staging_root),
            strict=True,
        )
    )
    for role, path in (
        ("plan", args.plan),
        ("requirements", args.requirements),
        ("consumption", args.consumption),
        ("weights", args.weights),
    ):
        write_json(path, outputs[role])
    print(json.dumps({"installed_weights": outputs["consumption"]["installed_weights"]}))


if __name__ == "__main__":
    main()
