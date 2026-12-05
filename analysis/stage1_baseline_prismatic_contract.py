"""Independent small-input/source-derived role references; not launch approval."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from georeuse.experiments.baseline_prismatic_runtime import CFG, TEXT_FIELDS, layout_contract

ROOT = Path(__file__).resolve().parents[1]


def verified(path, digest):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT) or path.stat().st_size > 1000000:
        raise ValueError("Bounded local project input required")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Archived independent input/source hash changed")
    return data


def references():
    source_record = json.loads(
        (ROOT / "analysis/stage1_baseline_prismatic_provider_sources_20261011.json").read_text()
    )
    input_record = json.loads(
        (ROOT / "analysis/stage1_baseline_prismatic_provider_configs_20261011.json").read_text()
    )
    inputs = {
        name: json.loads(verified(pin["archive"], pin["sha256"]))
        for name, pin in input_record["files"].items()
    }
    sources = {
        path: verified(pin["archive"], pin["sha256"])
        for path, pin in source_record["files"].items()
    }
    llama = next(data for path, data in sources.items() if path.endswith("/configuration_llama.py"))
    klass = next(
        node
        for node in ast.parse(llama).body
        if isinstance(node, ast.ClassDef) and node.name == "LlamaConfig"
    )
    init = next(
        node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    defaults = {
        arg.arg: ast.literal_eval(value)
        for arg, value in zip(
            init.args.args[-len(init.args.defaults) :], init.args.defaults, strict=True
        )
        if arg.arg in TEXT_FIELDS
    }
    effective = {**defaults, **inputs["config.json"]["text_config"]}
    if effective["num_key_value_heads"] is None:
        defaults["num_key_value_heads"] = effective["num_attention_heads"]
    if effective["head_dim"] is None:
        defaults["head_dim"] = effective["hidden_size"] // effective["num_attention_heads"]
    timm = next(
        data
        for path, data in sources.items()
        if path.endswith("/timm/models/vision_transformer.py")
    )
    declarations = {}
    for node in ast.parse(timm).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for statement in node.body:
            if (
                isinstance(statement, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "model_args"
                    for target in statement.targets
                )
                and isinstance(statement.value, ast.Call)
            ):
                declarations[node.name] = {
                    keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in statement.value.keywords
                    if keyword.arg in ("embed_dim", "depth")
                }
    models = inputs["config.json"]["timm_model_ids"]
    selected = [declarations[name.split(".", 1)[0]] for name in models]
    vision = (
        selected[0]["embed_dim"],
        selected[1]["embed_dim"],
        selected[0]["depth"],
        selected[1]["depth"],
    )
    stats = inputs["dataset_statistics.json"]
    if list(stats) != ["libero_spatial_no_noops"]:
        raise ValueError("Exact independently pinned normalization scope changed")
    if (
        len(stats["libero_spatial_no_noops"]["action"]["q01"]) != 7
        or len(stats["libero_spatial_no_noops"]["proprio"]["q01"]) != 8
    ):
        raise ValueError("Pinned LIBERO action/proprio dimensions differ from 7/8")
    contracts = {}
    # These are engineering source-derived expectations, not observed model outputs.
    for mode, use_cache in (("full_inference", False), ("faithful_cache", True)):
        contracts[mode] = layout_contract(
            inputs["config.json"],
            inputs["preprocessor_config.json"],
            inputs["tokenizer_config.json"],
            stats,
            text_defaults=defaults,
            vision=vision,
            cfg={**CFG, "use_vla_cache": use_cache, "unnorm_key": next(iter(stats))},
            attention="sdpa",
        )
    return {
        "scope": "source-derived required Python role reference, not live backend evidence",
        "contracts": contracts,
        "vision_dimensions_depths": list(vision),
        "source_files": source_record["files"],
        "input_files": input_record["files"],
        "attention_branch": "sdpa",
        "attention_branch_live_validated": False,
        "actual_model_loader_validated": False,
        "checkpoint_consumption_verified": False,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "analysis") or output.exists():
        raise ValueError("New exclusive analysis output required")
    record = references()
    with output.open("x") as sink:
        json.dump(record, sink, indent=2)
    print(
        json.dumps(
            {"conditions": len(record["contracts"]), "vision": record["vision_dimensions_depths"]}
        )
    )


if __name__ == "__main__":
    main()
