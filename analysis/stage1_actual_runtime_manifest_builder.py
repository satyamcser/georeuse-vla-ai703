"""Build the actual-policy runtime manifest before constructing any policy object."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
REPO = ROOT / "repo"
ENV = ROOT / "envs/micromamba/envs/openvla-oft-vla-cache"
UPSTREAM = (
    ROOT / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b" / "src/openvla-oft"
)
CACHE_MODULES = ROOT / "cache/huggingface/modules"
CHECKPOINT = UPSTREAM / "checkpoints/openvla-7b-oft-finetuned-libero-spatial"
SOURCE_BOOK = REPO / "analysis/stage1_full_policy_generated_source_book_20261011.json"
SOURCE_BOOK_SHA256 = "be109d7be2c911423d2857c3afbc4079439908acd742e4e5c6ad6e7461a980b2"
PREIMPORT = REPO / "analysis/stage1_actual_runtime_manifest_preimport_pins_v2_20261014.json"
PREIMPORT_SHA256 = "d0659d44b3e3a9ba0e883c907ecfeab2487f709e0fba70d6797d1be5f45ef5e8"
SUPPLEMENTAL = REPO / "analysis/stage1_actual_runtime_manifest_supplemental_pins_v2_20261014.json"
OBSERVER = REPO / "analysis/stage1_actual_runtime_manifest_observer_pins_20261013.json"
DYNAMIC_PINS = REPO / "analysis/stage1_actual_runtime_manifest_dynamic_pins_20261013.json"
INVENTORY = (
    REPO / "artifacts/remote/stage1-actual-runtime-inventory-20261013T0340KST-v2/inventory.json"
)
INVENTORY_SHA256 = "e4e15e393f0fc7a7424cddc771a5bbadb0d978dcd520d595b6693b6faf099b7f"
ARCHIVE = REPO / "artifacts/remote/stage1_actual_runtime_manifest_sources_20261014"
MAX_PIN_BYTES = 256 * 1024 * 1024
DYNAMIC = "transformers_modules.openvla-7b-oft-finetuned-libero-spatial"
DYNAMIC_ROOT = (
    ROOT / "cache/huggingface/modules/transformers_modules/openvla-7b-oft-finetuned-libero-spatial"
)


def bounded_sha256(path, expected):
    path = Path(path)
    before = path.stat()
    if not path.is_file() or before.st_size > MAX_PIN_BYTES:
        raise ValueError(f"Missing, non-regular or oversized pinned input: {path}")
    digest = hashlib.sha256()
    read = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            read += len(block)
            if read > MAX_PIN_BYTES:
                raise ValueError(f"Pinned input exceeded bound while reading: {path}")
            digest.update(block)
    after = path.stat()
    stable = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, name) != getattr(after, name) for name in stable):
        raise ValueError(f"Pinned input changed while reading: {path}")
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Pinned input hash differs: {path}")
    return actual


def verify_preimport_pins():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CUDA must be hidden before imports")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Hugging Face and Transformers must be offline before imports")
    if (
        os.environ.get("USE_TF") != "0"
        or os.environ.get("USE_FLAX") != "0"
        or os.environ.get("USE_TORCH") != "1"
    ):
        raise ValueError("Only the pinned Torch backend may be importable")
    bounded_sha256(PREIMPORT, PREIMPORT_SHA256)
    bounded_sha256(SOURCE_BOOK, SOURCE_BOOK_SHA256)
    book = json.loads(PREIMPORT.read_text())
    if (
        set(book)
        != {
            "schema",
            "declared_at_utc",
            "scope",
            "authority",
            "policy_objects_constructed",
            "source_pins",
            "gpu_launch_authorized",
            "stage1_exit_certified",
        }
        or book["schema"] != "stage1-actual-runtime-preimport-pins-v1"
        or book["scope"]
        != "broad prerequisite import-integrity guard only; not exact runtime membership"
        or book["authority"] != {"path": str(SOURCE_BOOK), "sha256": SOURCE_BOOK_SHA256}
        or book["policy_objects_constructed"] != 0
        or book["gpu_launch_authorized"] is not False
        or book["stage1_exit_certified"] is not False
    ):
        raise ValueError("Exact predeclared pre-import pin manifest required")
    pins = book["source_pins"]
    if type(pins) is not dict or len(pins) != 115:
        raise ValueError("Complete predeclared pre-import pin set required")
    for path, expected in pins.items():
        bounded_sha256(path, expected)
    return pins


def _canonical(value):
    return f"{value.__module__}.{value.__qualname__}"


def class_inventory():
    """Import pinned class APIs only; construct no runtime instances."""
    sys.path[:0] = [str(REPO), str(UPSTREAM), str(CACHE_MODULES)]
    from timm.layers.attention_pool import AttentionPoolLatent
    from timm.layers.mlp import Mlp
    from timm.layers.patch_embed import PatchEmbed
    from timm.models.vision_transformer import Attention, Block, LayerScale, VisionTransformer
    from torch.nn import (
        GELU,
        Conv2d,
        Dropout,
        Embedding,
        Identity,
        LayerNorm,
        Linear,
        ModuleList,
        ReLU,
        Sequential,
        SiLU,
    )
    from transformers import PretrainedConfig, PreTrainedModel
    from transformers.cache_utils import Cache, DynamicCache
    from transformers.image_processing_utils import ImageProcessingMixin
    from transformers.models.llama.configuration_llama import LlamaConfig
    from transformers.models.llama.modeling_llama import (
        LlamaDecoderLayer,
        LlamaForCausalLM,
        LlamaMLP,
        LlamaModel,
        LlamaRMSNorm,
        LlamaRotaryEmbedding,
        LlamaSdpaAttention,
        apply_rotary_pos_emb,
        repeat_kv,
    )
    from transformers.models.llama.tokenization_llama_fast import LlamaTokenizerFast
    from transformers.processing_utils import ProcessorMixin

    from georeuse.experiments.baseline_prismatic_architecture import (
        declared_registered_graph,
    )

    bindings = {
        "timm.models.vision_transformer.VisionTransformer": VisionTransformer,
        "timm.models.vision_transformer.Block": Block,
        "timm.models.vision_transformer.Attention": Attention,
        "timm.models.vision_transformer.LayerScale": LayerScale,
        "timm.layers.attention_pool.AttentionPoolLatent": AttentionPoolLatent,
        "timm.layers.patch_embed.PatchEmbed": PatchEmbed,
        "timm.layers.mlp.Mlp": Mlp,
        "torch.nn.modules.conv.Conv2d": Conv2d,
        "torch.nn.modules.dropout.Dropout": Dropout,
        "torch.nn.modules.sparse.Embedding": Embedding,
        "torch.nn.modules.activation.GELU": GELU,
        "torch.nn.modules.linear.Identity": Identity,
        "torch.nn.modules.normalization.LayerNorm": LayerNorm,
        "torch.nn.modules.linear.Linear": Linear,
        "torch.nn.modules.container.ModuleList": ModuleList,
        "torch.nn.modules.activation.ReLU": ReLU,
        "torch.nn.modules.container.Sequential": Sequential,
        "torch.nn.modules.activation.SiLU": SiLU,
        "transformers.models.llama.modeling_llama.LlamaDecoderLayer": LlamaDecoderLayer,
        "transformers.models.llama.modeling_llama.LlamaForCausalLM": LlamaForCausalLM,
        "transformers.models.llama.modeling_llama.LlamaMLP": LlamaMLP,
        "transformers.models.llama.modeling_llama.LlamaModel": LlamaModel,
        "transformers.models.llama.modeling_llama.LlamaRMSNorm": LlamaRMSNorm,
        "transformers.models.llama.modeling_llama.LlamaRotaryEmbedding": LlamaRotaryEmbedding,
        "transformers.models.llama.modeling_llama.LlamaSdpaAttention": LlamaSdpaAttention,
        "transformers.models.llama.tokenization_llama_fast.LlamaTokenizerFast": LlamaTokenizerFast,
        "transformers.models.llama.configuration_llama.LlamaConfig": LlamaConfig,
    }
    base_classes = (
        PretrainedConfig,
        PreTrainedModel,
        ImageProcessingMixin,
        ProcessorMixin,
        Cache,
        DynamicCache,
    )
    graph = declared_registered_graph()
    dynamic_model = f"{DYNAMIC}.modeling_prismatic"
    dynamic_processing = f"{DYNAMIC}.processing_prismatic"
    dynamic_configuration = f"{DYNAMIC}.configuration_prismatic"
    static = {
        "experiments.robot.libero.run_libero_eval.GenerateConfig": (
            UPSTREAM / "experiments/robot/libero/run_libero_eval.py",
            "GenerateConfig",
            "builtins.object",
        ),
        f"{dynamic_model}.PrismaticVisionBackbone": (
            CHECKPOINT / "modeling_prismatic.py",
            "PrismaticVisionBackbone",
            "torch.nn.modules.module.Module",
        ),
        f"{dynamic_model}.PrismaticProjector": (
            CHECKPOINT / "modeling_prismatic.py",
            "PrismaticProjector",
            "torch.nn.modules.module.Module",
        ),
        f"{dynamic_model}.PrismaticPreTrainedModel": (
            CHECKPOINT / "modeling_prismatic.py",
            "PrismaticPreTrainedModel",
            "transformers.modeling_utils.PreTrainedModel",
        ),
        f"{dynamic_model}.PrismaticForConditionalGeneration": (
            CHECKPOINT / "modeling_prismatic.py",
            "PrismaticForConditionalGeneration",
            f"{dynamic_model}.PrismaticPreTrainedModel",
        ),
        f"{dynamic_model}.OpenVLAForActionPrediction": (
            CHECKPOINT / "modeling_prismatic.py",
            "OpenVLAForActionPrediction",
            f"{dynamic_model}.PrismaticForConditionalGeneration",
        ),
        f"{dynamic_processing}.PrismaticImageProcessor": (
            CHECKPOINT / "processing_prismatic.py",
            "PrismaticImageProcessor",
            "transformers.image_processing_base.ImageProcessingMixin",
        ),
        f"{dynamic_processing}.PrismaticProcessor": (
            CHECKPOINT / "processing_prismatic.py",
            "PrismaticProcessor",
            "transformers.processing_utils.ProcessorMixin",
        ),
        f"{dynamic_configuration}.PrismaticConfig": (
            CHECKPOINT / "configuration_prismatic.py",
            "PrismaticConfig",
            "transformers.configuration_utils.PretrainedConfig",
        ),
        f"{dynamic_configuration}.OpenVLAConfig": (
            CHECKPOINT / "configuration_prismatic.py",
            "OpenVLAConfig",
            f"{dynamic_configuration}.PrismaticConfig",
        ),
        "prismatic.models.action_heads.L1RegressionActionHead": (
            UPSTREAM / "prismatic/models/action_heads.py",
            "L1RegressionActionHead",
            "torch.nn.modules.module.Module",
        ),
        "prismatic.models.action_heads.MLPResNet": (
            UPSTREAM / "prismatic/models/action_heads.py",
            "MLPResNet",
            "torch.nn.modules.module.Module",
        ),
        "prismatic.models.action_heads.MLPResNetBlock": (
            UPSTREAM / "prismatic/models/action_heads.py",
            "MLPResNetBlock",
            "torch.nn.modules.module.Module",
        ),
        "prismatic.models.projectors.ProprioProjector": (
            UPSTREAM / "prismatic/models/projectors.py",
            "ProprioProjector",
            "torch.nn.modules.module.Module",
        ),
    }
    static_bindings = {
        "experiments.robot.libero.run_libero_eval.GenerateConfig": (
            "experiments.robot.libero.run_libero_eval.GenerateConfig"
        ),
        "modeling_prismatic.OpenVLAForActionPrediction": (
            f"{dynamic_model}.OpenVLAForActionPrediction"
        ),
        "modeling_prismatic.PrismaticVisionBackbone": (f"{dynamic_model}.PrismaticVisionBackbone"),
        "modeling_prismatic.PrismaticProjector": f"{dynamic_model}.PrismaticProjector",
        "processing_prismatic.PrismaticProcessor": f"{dynamic_processing}.PrismaticProcessor",
        "processing_prismatic.PrismaticImageProcessor": (
            f"{dynamic_processing}.PrismaticImageProcessor"
        ),
        "configuration_prismatic.OpenVLAConfig": f"{dynamic_configuration}.OpenVLAConfig",
        **{key: key for key in static if key.startswith("prismatic.models.")},
    }
    required = {node["class"] for node in graph["nodes"].values()}
    if required != bindings.keys() | static_bindings.keys():
        raise ValueError("Architecture class binding set differs")
    all_classes = {}
    for value in (*bindings.values(), *base_classes):
        for member in inspect.getmro(value):
            if member is not object:
                all_classes[_canonical(member)] = member
    inventory = {
        label: {
            "module": value.__module__,
            "qualname": value.__qualname__,
            "source": inspect.getsourcefile(value),
            "bases": [_canonical(base) for base in value.__bases__],
            "mro": [_canonical(member) for member in inspect.getmro(value)],
        }
        for label, value in sorted(all_classes.items())
    }
    for label, (source, qualname, base) in static.items():
        if base == "builtins.object":
            mro = [label, base]
        else:
            if base not in inventory:
                raise ValueError(f"Static class base absent from pinned API inventory: {base}")
            mro = [label, *inventory[base]["mro"]]
        inventory[label] = {
            "module": label.rsplit(".", 1)[0],
            "qualname": qualname,
            "source": str(source),
            "bases": [base],
            "mro": mro,
        }
    if "tensorflow" in sys.modules:
        raise ValueError("Unselected TensorFlow backend imported")
    selected_globals = {
        "Cache": {"kind": "class", "class": _canonical(Cache)},
        "DynamicCache": {"kind": "class", "class": _canonical(DynamicCache)},
        "apply_rotary_pos_emb": {
            "kind": "function",
            "module": apply_rotary_pos_emb.__module__,
            "qualname": apply_rotary_pos_emb.__qualname__,
            "source": inspect.getsourcefile(apply_rotary_pos_emb),
            "firstlineno": apply_rotary_pos_emb.__code__.co_firstlineno,
        },
        "repeat_kv": {
            "kind": "function",
            "module": repeat_kv.__module__,
            "qualname": repeat_kv.__qualname__,
            "source": inspect.getsourcefile(repeat_kv),
            "firstlineno": repeat_kv.__code__.co_firstlineno,
        },
    }
    return {
        "scope": "pinned class API inventory before policy construction",
        "policy_objects_constructed": 0,
        "classes": dict(sorted(inventory.items())),
        "placeholder_bindings": {
            **{key: _canonical(value) for key, value in sorted(bindings.items())},
            **dict(sorted(static_bindings.items())),
        },
        "graph_nodes": len(graph["nodes"]),
        "graph_aliases": len(graph["aliases"]),
        "vision_wrappers": len(graph["wrappers"]),
        "selected_globals": selected_globals,
    }


def _load_pin_record(path, schema):
    record = json.loads(path.read_text())
    if (
        type(record) is not dict
        or record.get("schema") != schema
        or record.get("policy_objects_constructed") != 0
        or record.get("gpu_launch_authorized") is not False
        or record.get("stage1_exit_certified") is not False
        or type(record.get("source_pins")) is not dict
    ):
        raise ValueError(f"Exact source pin record required: {path}")
    return record["source_pins"]


def _archive_path(source):
    source = Path(source)
    try:
        relative = source.relative_to(ROOT)
    except ValueError as error:
        raise ValueError(f"Runtime source is outside the allowed remote root: {source}") from error
    return ARCHIVE / relative


def _ast_indexes(source):
    tree = ast.parse(source.read_bytes())
    classes, functions = {}, {}

    def visit(body, prefix=()):
        for node in body:
            if isinstance(node, ast.ClassDef):
                qualname = ".".join((*prefix, node.name))
                methods = {}
                for member in node.body:
                    if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    decorators = [ast.unparse(value) for value in member.decorator_list]
                    if any(value in ("property", "cached_property") for value in decorators):
                        continue
                    methods[member.name] = {
                        "path": None,
                        "qualname": f"{qualname}.{member.name}",
                        "firstlineno": member.lineno,
                        "decorators": decorators,
                    }
                classes[qualname] = {
                    "bases": [ast.unparse(value) for value in node.bases],
                    "methods": methods,
                }
                visit(node.body, (*prefix, node.name))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join((*prefix, node.name))
                functions[qualname] = {
                    "path": None,
                    "qualname": qualname,
                    "firstlineno": node.lineno,
                }
                visit(node.body, (*prefix, node.name, "<locals>"))

    visit(tree.body)
    return classes, functions


def _manifest_inventory():
    bounded_sha256(INVENTORY, INVENTORY_SHA256)
    value = json.loads(INVENTORY.read_text())
    if (
        type(value) is not dict
        or value.get("scope") != "pinned class API inventory before policy construction"
        or value.get("policy_objects_constructed") != 0
        or type(value.get("classes")) is not dict
        or len(value["classes"]) != 59
        or type(value.get("placeholder_bindings")) is not dict
        or value.get("graph_nodes") != 1600
        or value.get("graph_aliases") != 8
        or value.get("vision_wrappers") != 48
        or set(value.get("selected_globals", {}))
        != {"Cache", "DynamicCache", "apply_rotary_pos_emb", "repeat_kv"}
    ):
        raise ValueError("Exact complete pre-policy inventory required")
    return value


def _runtime_class_source(label, entry):
    if not label.startswith(DYNAMIC + "."):
        return entry["source"]
    module = label[len(DYNAMIC) + 1 :].split(".", 1)[0]
    if module not in {"configuration_prismatic", "modeling_prismatic", "processing_prismatic"}:
        raise ValueError(f"Unsupported generated module in exact inventory: {label}")
    return str(DYNAMIC_ROOT / f"{module}.py")


def _observer_origins(indexes):
    module_functions = {
        str(REPO / "georeuse/experiments/baseline_installed_weights.py"): None,
        str(REPO / "georeuse/experiments/baseline_native_bindings.py"): None,
        str(REPO / "georeuse/experiments/baseline_prismatic_runtime.py"): None,
        str(REPO / "georeuse/experiments/baseline_tokenizer_state.py"): None,
    }
    class_methods = {
        str(REPO / "georeuse/experiments/baseline_installed_weights.py"): "InstalledWeightReader",
        str(REPO / "georeuse/experiments/baseline_native_bindings.py"): "NativeBindingWitness",
        str(REPO / "georeuse/experiments/baseline_prismatic_runtime.py"): "PrismaticRuntimeWitness",
        str(REPO / "georeuse/experiments/baseline_tokenizer_state.py"): "TokenizerStateWitness",
    }
    explicit = {
        str(REPO / "georeuse/experiments/baseline_full_policy.py"): (
            "FullPolicyReader.read",
            "FullPolicyReader._python",
            "FullPolicyReader._flags",
            "FullPolicyReader._state",
            "backend_bindings",
            "_merge",
            "_observer_functions",
        ),
        str(REPO / "georeuse/experiments/baseline_runtime_graph.py"): ("_literal", "_raw"),
        str(REPO / "georeuse/experiments/baseline_runtime_capture.py"): (
            "_inspect_callables",
            "_same_bindings",
            "callable_source_pins",
        ),
        str(REPO / "analysis/stage1_baseline_input_audit.py"): ("file_pin",),
        str(ENV / "lib/python3.10/random.py"): ("Random.getstate",),
        str(ENV / "lib/python3.10/site-packages/torch/random.py"): ("get_rng_state",),
        str(ENV / "lib/python3.10/site-packages/torch/cuda/random.py"): ("get_rng_state",),
        str(ENV / "lib/python3.10/site-packages/torch/cuda/__init__.py"): ("is_initialized",),
    }
    origins = []
    for path in module_functions:
        _, functions = indexes[path]
        names = sorted(name for name in functions if "." not in name)
        if not names:
            raise ValueError(f"No module-owned observer functions: {path}")
        explicit[path] = tuple(names)
    for path, class_name in class_methods.items():
        classes, _ = indexes[path]
        methods = classes[class_name]["methods"]
        names = sorted(
            f"{class_name}.{name}"
            for name, value in methods.items()
            if not any(
                decorator in ("property", "cached_property", "staticmethod", "classmethod")
                for decorator in value["decorators"]
            )
        )
        explicit[path] = (*explicit[path], *names)
    for path, names in explicit.items():
        functions = indexes[path][1]
        for name in names:
            if name not in functions:
                raise ValueError(f"Observer callable absent from pinned source: {path}:{name}")
            origin = dict(functions[name])
            origin["path"] = path
            origins.append(origin)
    return origins


def exact_runtime_manifest():
    """Assemble and validate the exact source manifest without importing policy code."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from georeuse.experiments.baseline_prismatic_architecture import (
        declared_registered_graph,
    )
    from georeuse.experiments.baseline_runtime_manifest import validate_runtime_manifest

    inventory = _manifest_inventory()
    preimport = _load_pin_record(PREIMPORT, "stage1-actual-runtime-preimport-pins-v1")
    supplemental = _load_pin_record(SUPPLEMENTAL, "stage1-actual-runtime-supplemental-pins-v1")
    observer = _load_pin_record(OBSERVER, "stage1-actual-runtime-observer-pins-v1")
    dynamic = _load_pin_record(DYNAMIC_PINS, "stage1-actual-runtime-dynamic-pins-v1")
    available_pins = {**preimport, **supplemental, **observer, **dynamic}

    needed = {_runtime_class_source(label, entry) for label, entry in inventory["classes"].items()}
    needed.update(
        {
            str(REPO / "georeuse/experiments/baseline_full_policy.py"),
            str(REPO / "georeuse/experiments/baseline_installed_weights.py"),
            str(REPO / "georeuse/experiments/baseline_native_bindings.py"),
            str(REPO / "georeuse/experiments/baseline_prismatic_runtime.py"),
            str(REPO / "georeuse/experiments/baseline_tokenizer_state.py"),
            str(REPO / "georeuse/experiments/baseline_runtime_capture.py"),
            str(REPO / "georeuse/experiments/baseline_runtime_graph.py"),
            str(REPO / "analysis/stage1_baseline_input_audit.py"),
            str(ENV / "lib/python3.10/random.py"),
            str(ENV / "lib/python3.10/dataclasses.py"),
            str(ENV / "lib/python3.10/site-packages/torch/random.py"),
            str(ENV / "lib/python3.10/site-packages/torch/cuda/random.py"),
            str(ENV / "lib/python3.10/site-packages/torch/cuda/__init__.py"),
            str(ENV / "lib/python3.10/site-packages/transformers/models/auto/auto_factory.py"),
        }
    )
    needed.update(
        value["source"]
        for value in inventory["selected_globals"].values()
        if value["kind"] == "function"
    )
    missing_pins = needed - available_pins.keys()
    if missing_pins:
        raise ValueError(f"Missing independently declared source pins: {sorted(missing_pins)}")
    sources, indexes = {}, {}
    for path in sorted(needed):
        archive = _archive_path(path)
        digest = bounded_sha256(archive, available_pins[path])
        sources[path] = {"archive": str(archive), "sha256": digest}
        indexes[path] = _ast_indexes(archive)

    classes = {}
    for label, entry in inventory["classes"].items():
        path, qualname = _runtime_class_source(label, entry), entry["qualname"]
        source_class = indexes[path][0].get(qualname)
        if source_class is None:
            raise ValueError(f"Pinned class absent from source: {label}")
        methods = {}
        for name, origin in source_class["methods"].items():
            methods[name] = {**origin, "path": path}
        if label == "experiments.robot.libero.run_libero_eval.GenerateConfig":
            generated_sources = [path, str(ENV / "lib/python3.10/dataclasses.py")]
            methods.update(
                {
                    name: {"generated_sources": generated_sources}
                    for name in ("__init__", "__repr__", "__eq__")
                }
            )
        classes[label] = {
            "path": path,
            "qualname": qualname,
            "bases": source_class["bases"],
            "base_classes": entry["bases"],
            "mro": entry["mro"],
            "methods": methods,
        }

    declared = declared_registered_graph()
    bindings = inventory["placeholder_bindings"]
    nodes = {
        path: {"class": bindings[node["class"]], "children": node["children"]}
        for path, node in declared["nodes"].items()
    }
    wrapper_path = str(DYNAMIC_ROOT / "modeling_prismatic.py")
    wrapper_origin = dict(indexes[wrapper_path][1]["_ls_new_forward"])
    wrapper_origin["path"] = wrapper_path
    wrappers = [
        {
            "kind": value["kind"],
            "owner": value["owner"],
            "origin": wrapper_origin,
            "metadata": value["metadata"],
        }
        for value in declared["wrappers"]
    ]
    factory_path = str(
        ENV / "lib/python3.10/site-packages/transformers/models/auto/auto_factory.py"
    )
    factory_origin = dict(indexes[factory_path][1]["add_generation_mixin_to_remote_model"])
    factory_origin["path"] = factory_path
    wrappers.append(
        {
            "kind": "generated-class-mixin",
            "owner": "root:model",
            "origin": factory_origin,
            "metadata": {
                "exported_base": f"{DYNAMIC}.modeling_prismatic.OpenVLAForActionPrediction",
                "mixin": "transformers.generation.utils.GenerationMixin",
            },
        }
    )
    globals_ = {}
    for name, value in inventory["selected_globals"].items():
        if value["kind"] == "class":
            globals_[name] = value
        else:
            globals_[name] = {
                "kind": "function",
                "origin": {
                    "path": value["source"],
                    "qualname": value["qualname"],
                    "firstlineno": value["firstlineno"],
                },
            }
    generated_sources = [
        str(UPSTREAM / "experiments/robot/libero/run_libero_eval.py"),
        str(ENV / "lib/python3.10/dataclasses.py"),
    ]
    manifest = {
        "schema": "source-declared-runtime-manifest-v1",
        "scope": "pre-initialize exact registered Python runtime sources",
        "sources": sources,
        "classes": classes,
        "nodes": nodes,
        "aliases": declared["aliases"],
        "globals": globals_,
        "wrappers": wrappers,
        "observer_callables": _observer_origins(indexes),
        "generated_sources": generated_sources,
    }
    pins = validate_runtime_manifest(manifest)
    if pins != {path: value["sha256"] for path, value in sources.items()}:
        raise ValueError("Validated runtime pins differ from exact source dictionary")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.inventory == (args.manifest is not None):
        raise ValueError("Select exactly one of --inventory or --manifest OUTPUT")
    if args.inventory:
        verify_preimport_pins()
        print(json.dumps(class_inventory(), indent=2, sort_keys=True))
        return
    manifest = exact_runtime_manifest()
    if not args.manifest.parent.is_dir():
        raise ValueError("Predeclared manifest output directory must already exist")
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    with args.manifest.open("x") as stream:
        stream.write(payload)
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "sources": len(manifest["sources"]),
                "classes": len(manifest["classes"]),
                "nodes": len(manifest["nodes"]),
                "aliases": len(manifest["aliases"]),
                "wrappers": len(manifest["wrappers"]),
                "observer_callables": len(manifest["observer_callables"]),
                "policy_objects_constructed": 0,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
