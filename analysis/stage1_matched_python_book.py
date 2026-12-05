"""Assemble the comparison Python candidate from the pinned runtime declarations."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PROJECT = PurePosixPath("/rhome/satyam/projects/georeuse-vla")
MODEL_NAME = "openvla-7b-oft-finetuned-libero-spatial"
ARCHIVED_PACKAGE = PROJECT / "cache/huggingface/modules/transformers_modules" / MODEL_NAME
PROJECTION = "analysis/stage1_matched_policy_class_projection_20261201T1812Z.json"
DELTA = "analysis/stage1_matched_generated_model_reference_delta_20261201T1810Z.json"
MANIFEST = "artifacts/remote/stage1-actual-runtime-manifest-20261014T1210Z/runtime_manifest.json"
INITIALIZATION = "artifacts/remote/stage1-private-preparation-20261201T1212Z"
SOURCE_ARCHIVE = "artifacts/remote/stage1_actual_runtime_manifest_sources_20261014"
SOURCE_CLOSURE = "analysis/stage1_matched_python_source_closure_20261201T1844Z.json"
SOURCE_CLOSURE_SHA256 = "f9cca0e11061d4889feb2a1be638bfc4e957a614fc0bba62f4d3d7e6d89c26ac"
TORCH_MODULE = "torch.nn.modules.module.Module"
HUB_MIXIN = "transformers.utils.hub.PushToHubMixin"
HF_MODEL = "transformers.modeling_utils.PreTrainedModel"
RUNNER_SOURCES = {
    "baselines/vla_cache/run_libero_baseline_timing.py":
        "caa15211909059c1381846e9859f7d3d67c9fe1f514cf97cc207aef2138e0ba7",
    "analysis/stage1_observer_control_capture.py":
        "1154d6b1820399af7fd202f97a442baea5e815bf15c1d3bc60283474a6f40d58",
    "baselines/vla_cache/run_libero_subset_eval.py":
        "d4f8b821e8c1196742a25389648933cdbc55301cd8ada995152cc3adb5780d37",
    "baselines/vla_cache/run_libero_matched_connection.py":
        "164445a42c8a66575b3f4546f55fe073f68db0a79fd701875358cbbe41035042",
    "baselines/vla_cache/matched_python_ownership.py":
        "500cd33ed990cf930e549f80bf6b57a53e44a2892264b80db3410d91d7643491",
    "analysis/stage1_baseline_timing_report.py":
        "8fe470a0c47f02024f655bec83a2cf6745021a2a8198fce57b9edd62ee302740",
}


def _read(path):
    raw = (ROOT / path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _archived_ast(path, source_pins):
    raw = (ROOT / SOURCE_ARCHIVE / PurePosixPath(path).relative_to(PROJECT)).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source_pins[path]:
        raise ValueError(f"Archived class source pin changed: {path}")
    return ast.parse(raw).body


def _apply_source_aliases(catalog, source_pins):
    def class_body(label, member):
        path = catalog[label]["method_origins"][member]["path"]
        body = _archived_ast(path, source_pins)
        declaration, = [
            n for n in body if isinstance(n, ast.ClassDef) and n.name == catalog[label]["name"]
        ]
        return body, declaration, path

    body, module, path = class_body(TORCH_MODULE, "__init__")
    forwards = {
        field.target.id: field.value.id for field in module.body
        if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
        and isinstance(field.value, ast.Name)
    }
    if forwards.get("forward") != "_forward_unimplemented" or forwards.get("__call__") != "_wrapped_call_impl":
        raise ValueError("Torch Module call and forward assignments differ")
    original, = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == "_forward_unimplemented"]
    module_methods = catalog[TORCH_MODULE]["method_origins"]
    module_methods["forward"] = {"path": path, "firstlineno": original.lineno, "name": original.name}
    module_methods["__call__"] = module_methods["_wrapped_call_impl"]

    _, model, _ = class_body(HF_MODEL, "cuda")
    for method in ("to", "cuda", "push_to_hub"):
        owner = "PushToHubMixin" if method == "push_to_hub" else "torch.nn.Module"
        wrapped, = [n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == method]
        if [ast.unparse(decorator) for decorator in wrapped.decorator_list] != [f"wraps({owner}.{method})"]:
            raise ValueError(f"Transformers original wrap target differs: {method}")
        target = HUB_MIXIN if method == "push_to_hub" else TORCH_MODULE
        catalog[HF_MODEL]["method_origins"][method] = catalog[target]["method_origins"][method]

    for label, anchor in (
        ("transformers.configuration_utils.PretrainedConfig", "__init__"),
        ("transformers.image_processing_base.ImageProcessingMixin", "__init__"),
        ("transformers.processing_utils.ProcessorMixin", "__init__"),
        ("transformers.tokenization_utils_base.PreTrainedTokenizerBase", "__init__"),
    ):
        body, cls, _ = class_body(label, anchor)
        slot = cls.name + ".push_to_hub"
        assignment = slot + " = copy_func(" + slot + ")"
        if not any(isinstance(n, ast.Assign) and ast.unparse(n) == assignment for n in body):
            raise ValueError(f"Transformers copied method assignment differs: {slot}")
        if HUB_MIXIN not in catalog[label]["mro"]:
            raise ValueError(f"Transformers copied method inherited target differs: {slot}")
        catalog[label]["method_origins"]["push_to_hub"] = catalog[HUB_MIXIN]["method_origins"]["push_to_hub"]


def _declare_matched_runner(classes, endpoints, sources):
    bodies = {}
    for relative, expected in RUNNER_SOURCES.items():
        raw = (ROOT / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Matched runner source changed: {relative}")
        sources[str(PROJECT / "repo" / relative)] = expected
        bodies[relative] = ast.parse(raw).body

    def origin(relative, node):
        if node.decorator_list:
            raise ValueError("Independently declared runner callable is decorated")
        return {
            "path": str(PROJECT / "repo" / relative),
            "name": node.name, "firstlineno": node.lineno,
        }

    subset = "baselines/vla_cache/run_libero_subset_eval.py"
    connector = "baselines/vla_cache/run_libero_matched_connection.py"
    for role, relative, function in (
        ("geometry_installer", subset, "_install_same_frame_geometry_trace"),
        ("selection_installer", subset, "_install_vla_cache_selection_trace"),
        ("video_installer", subset, "_install_skip_rollout_video"),
        ("matched_case_connection", connector, "run_matched_private_case"),
    ):
        node, = [n for n in bodies[relative] if isinstance(n, ast.FunctionDef) and n.name == function]
        endpoints[role] = {
            "module": relative.removesuffix(".py").replace("/", "."),
            "name": function, "origin": origin(relative, node),
        }

    hook, = [n for n in bodies[subset] if isinstance(n, ast.ClassDef) and n.name == "CandidateHooks"]
    if hook.bases or hook.decorator_list or hook.keywords:
        raise ValueError("Owned evaluator hook class declaration changed")
    module = subset.removesuffix(".py").replace("/", ".")
    label = f"{module}.{hook.name}"
    classes["owner_evaluator_hooks"] = {
        "module": module, "name": hook.name, "mro": [label, "builtins.object"],
        "methods": {label: {
            n.name + ":fget" if n.name == "names" else n.name:
                {"path": str(PROJECT / "repo" / subset), "name": n.name,
                 "firstlineno": min([n.lineno, *(d.lineno for d in n.decorator_list)])}
            for n in hook.body if isinstance(n, ast.FunctionDef)
        }},
    }


def build_book(dynamic_package=ARCHIVED_PACKAGE):
    """Return an offline declaration. A guarded import still has to verify it."""
    dynamic_package = PurePosixPath(dynamic_package)
    if dynamic_package != ARCHIVED_PACKAGE and (
        not dynamic_package.is_relative_to(PROJECT / "runs")
        or ".." in dynamic_package.parts
        or dynamic_package.parts[-2:] != ("transformers_modules", MODEL_NAME)
    ):
        raise ValueError("Expected a contained isolated dynamic model package")

    def source_path(path):
        path = PurePosixPath(path)
        if path.is_relative_to(ARCHIVED_PACKAGE):
            return str(dynamic_package / path.relative_to(ARCHIVED_PACKAGE))
        return str(path)

    def relocated(origin):
        return {**origin, "path": source_path(origin["path"])} if "path" in origin else dict(origin)

    projection, projection_sha = _read(PROJECTION)
    delta, delta_sha = _read(DELTA)
    manifest, manifest_sha = _read(MANIFEST)
    initialization, init_sha = _read(f"{INITIALIZATION}/gpu_initialization_reference.json")
    if (
        projection["runtime_manifest_sha256"] != manifest_sha
        or projection["generated_model_delta_sha256"] != delta_sha
        or initialization["runtime_manifest_sha256"] != manifest_sha
        or delta["accepted_initialization_reference_sha256"] != init_sha
    ):
        raise ValueError("Independent source declarations do not match their archived digests")

    catalog = projection["classes"]
    _apply_source_aliases(catalog, projection["source_pins"])
    roles = projection["role_classes"]
    instance_class = "timm.models.vision_transformer.LayerScale"
    exports = {
        **{label: label for label in catalog if label not in roles.values()},
        **roles,
    }
    classes = dict(delta["class_specs"])
    for role, label in exports.items():
        entry = catalog[label]
        classes[role] = {
            "module": entry["module"], "name": entry["name"], "mro": entry["mro"],
            "methods": {
                base: {name: relocated(spec) for name, spec in catalog[base]["method_origins"].items()}
                for base in entry["mro"] if base != "builtins.object"
            },
        }
    endpoints = {
        role: {**spec, "origin": relocated(spec["origin"])}
        for role, spec in delta["endpoint_specs"].items()
    }
    model_source = catalog[roles["model"]]["method_origins"]["predict_action"]["path"]
    functions = {
        node.name: node for node in _archived_ast(model_source, projection["source_pins"])
        if isinstance(node, ast.FunctionDef)
    }

    def original(node):
        if node.decorator_list:
            raise ValueError("Instance forward source declaration must bind the original function")
        return {"path": source_path(model_source), "name": node.name, "firstlineno": node.lineno}

    module = classes["model"]["module"]
    factory = functions["unpack_tuple"]
    wrapper, = [node for node in factory.body if isinstance(node, ast.FunctionDef)]
    bound = functions["_ls_new_forward"]
    endpoints["vision_forward_factory"] = {
        "module": module, "name": factory.name, "origin": original(factory),
    }
    endpoints["layer_scale_forward"] = {
        "module": module, "name": bound.name, "origin": original(bound),
    }
    registered = {
        path for path, spec in manifest["nodes"].items() if spec["class"] == instance_class
    }
    records = [spec for spec in manifest["wrappers"] if spec["kind"] == "bound-instance-forward"]
    if (
        not records or len(records) != len(registered)
        or {spec["owner"] for spec in records} != registered
        or any(
            spec["metadata"] != {"bound_module": True, "deleted_parameter": "gamma"}
            or spec["origin"] != {
                "path": model_source, "qualname": bound.name, "firstlineno": bound.lineno,
            } for spec in records
        )
    ):
        raise ValueError("Original LayerScale forward declaration differs from the instance inventory")
    instances = {
        instance_class: {"forward": {"kind": "bound-endpoint", "endpoint": "layer_scale_forward"}},
    }
    for role, blocks in zip(
        ("featurizer", "fused_featurizer"), initialization["contract"]["vision_blocks"], strict=True,
    ):
        instances[role] = {"forward": {
            "kind": "partial-factory", "endpoint": "vision_forward_factory",
            "origin": original(wrapper), "role": role, "indices": [blocks - 2],
        }}

    generated, _ = _read("analysis/stage1_full_policy_generated_prepared_source_book_20261011.json")
    prior_sources = generated["diagnostic_reference"]["sources"]
    preimport, _ = _read("analysis/stage1_actual_runtime_manifest_preimport_pins_v2_20261014.json")
    supplemental, _ = _read("analysis/stage1_actual_runtime_manifest_supplemental_pins_v2_20261014.json")
    closure, closure_sha = _read(SOURCE_CLOSURE)
    if closure_sha != SOURCE_CLOSURE_SHA256:
        raise ValueError("Independent Python source closure declaration differs")
    sources = {
        **prior_sources,
        **preimport["source_pins"],
        **supplemental["source_pins"],
        **{path: pin["sha256"] for path, pin in manifest["sources"].items()},
        **projection["source_pins"],
        **delta["source_pins"],
    }
    for path, digest in closure["source_pins"].items():
        if sources.setdefault(path, digest) != digest:
            raise ValueError(f"Conflicting source closure pin: {path}")
    _declare_matched_runner(classes, endpoints, sources)
    return {
        "schema": "source-declared-preinitialize-python-v1",
        "classes": classes,
        "endpoints": endpoints,
        "sources": {source_path(path): digest for path, digest in sources.items()},
        "generated_dataclasses": generated["diagnostic_reference"]["generated_dataclasses"],
        "generated_model_with_generation_mixin": True,
        "instance_methods": instances,
    }, {"projection_sha256": projection_sha, "layer_scale_forwards": len(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamic-package", default=str(ARCHIVED_PACKAGE))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    book, evidence = build_book(args.dynamic_package)
    with args.output.open("x") as sink:
        json.dump(book, sink, indent=2, sort_keys=True)
        sink.write("\n")
    print(json.dumps({**evidence, "classes": len(book["classes"]), "endpoints": len(book["endpoints"]),
                      "sources": len(book["sources"]), "launch_ready": False}))
