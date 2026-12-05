"""Explicit Prismatic Python roles; not native-state or weight certification."""

from __future__ import annotations

import copy
import functools
import inspect
import sys
from collections import OrderedDict
from pathlib import Path
from types import FunctionType, MethodType, ModuleType

from georeuse.experiments.baseline_runtime_capture import (
    _inspect_callables,
    _same_bindings,
    callable_source_pins,
    file_pin,
)
from georeuse.experiments.baseline_runtime_graph import _literal, _raw, capture_runtime_graph

CFG = {
    "model_family": "openvla",
    "use_l1_regression": True,
    "use_proprio": True,
    "use_diffusion": False,
    "use_film": False,
    "load_in_8bit": False,
    "load_in_4bit": False,
    "num_images_in_input": 2,
}
CLASSES = {
    "model": "OpenVLAForActionPrediction",
    "head": "L1RegressionActionHead",
    "proprio": "ProprioProjector",
    "processor": "PrismaticProcessor",
    "vision": "PrismaticVisionBackbone",
    "projector": "PrismaticProjector",
    "language": "LlamaForCausalLM",
    "decoder": "LlamaModel",
    "layers": "ModuleList",
    "featurizer": "VisionTransformer",
    "fused_featurizer": "VisionTransformer",
    "image_processor": "PrismaticImageProcessor",
    "tokenizer": "LlamaTokenizerFast",
    "model_config": "OpenVLAConfig",
    "text_config": "LlamaConfig",
    "language_config": "LlamaConfig",
}
TEXT_FIELDS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "pad_token_id",
    "max_position_embeddings",
    "head_dim",
    "rope_theta",
    "rope_scaling",
    "use_cache",
)
IMAGE_FIELDS = (
    "use_fused_vision_backbone",
    "image_resize_strategy",
    "input_sizes",
    "interpolations",
    "means",
    "stds",
    "tvf_resize_params",
    "tvf_crop_params",
    "tvf_normalize_params",
    "tvf_do_letterbox",
    "tvf_letterbox_fill",
)
FIELD_NAMES = {
    "cfg": (*CFG, "use_vla_cache", "unnorm_key"),
    "model": ("llm_dim", "pad_token_id", "vocab_size", "norm_stats"),
    "vision": ("num_images_in_input", "use_fused_vision_backbone", "embed_dim"),
    "projector": ("use_fused_vision_backbone", "vision_dim", "llm_dim"),
    "proprio": ("llm_dim", "proprio_dim"),
    "head": ("action_dim",),
    "featurizer": ("embed_dim",),
    "fused_featurizer": ("embed_dim",),
    "model_config": (
        "use_fused_vision_backbone",
        "image_sizes",
        "timm_model_ids",
        "timm_override_act_layers",
        "pad_token_id",
        "pad_to_multiple_of",
        "n_action_bins",
    ),
    "text_config": TEXT_FIELDS,
    "language_config": (*TEXT_FIELDS, "_attn_implementation_internal"),
    "image_processor": IMAGE_FIELDS,
    "tokenizer": (
        "_add_bos_token",
        "_add_eos_token",
        "legacy",
        "model_max_length",
        "padding_side",
        "truncation_side",
    ),
}


def _contract(contract):
    _typed(contract)
    if (
        type(contract) is not dict
        or set(contract)
        != {"scope", "fields", "decoder_layers", "vision_blocks", "attention_class"}
        or type(contract["fields"]) is not dict
        or set(contract["fields"]) != set(FIELD_NAMES)
    ):
        raise ValueError("Complete independent required-role contract required")
    for role, names in FIELD_NAMES.items():
        if type(contract["fields"][role]) is not dict or set(contract["fields"][role]) != set(
            names
        ):
            raise ValueError("Required field omitted or unknown field included")
    cfg = contract["fields"]["cfg"]
    if (
        any(type(cfg[k]) is not type(v) or cfg[k] != v for k, v in CFG.items())
        or type(cfg["use_vla_cache"]) is not bool
    ):
        raise ValueError("Unsupported independent baseline configuration")
    if type(contract["decoder_layers"]) is not int or not 1 <= contract["decoder_layers"] <= 128:
        raise ValueError("Unsupported independent decoder count")
    if (
        type(contract["vision_blocks"]) is not list
        or len(contract["vision_blocks"]) != 2
        or any(type(v) is not int or not 1 <= v <= 10000 for v in contract["vision_blocks"])
        or contract["attention_class"] not in ("LlamaSdpaAttention", "LlamaAttention")
    ):
        raise ValueError("Unsupported independent vision/attention branch")
    fields = contract["fields"]
    if (
        type(fields["head"]["action_dim"]) is not int
        or fields["head"]["action_dim"] != 7
        or type(fields["proprio"]["proprio_dim"]) is not int
        or fields["proprio"]["proprio_dim"] != 8
    ):
        raise ValueError("Unsupported independent action/proprio dimensions")
    expected_attention = "sdpa" if contract["attention_class"] == "LlamaSdpaAttention" else "eager"
    if (
        fields["language_config"]["_attn_implementation_internal"] != expected_attention
        or fields["text_config"]["num_hidden_layers"] != contract["decoder_layers"]
    ):
        raise ValueError("Independent decoder contract is inconsistent")


def _typed(value):
    return _literal(value, {"nodes": 4096, "bytes": 2 * 1024 * 1024})


def layout_contract(config, image, tokenizer, stats, *, text_defaults, vision, cfg, attention):
    """Pure explicit reference construction from independently pinned small inputs.

    Defaults, vision dimensions/depths and attention branch must be supplied;
    this never learns a reference from initialized components.
    """
    for value in (config, image, tokenizer, stats, text_defaults, cfg):
        if type(value) is not dict:
            raise ValueError("Explicit configuration dictionaries required")
    _typed((config, image, tokenizer, stats, text_defaults, cfg))
    if any(type(cfg.get(k)) is not type(v) or cfg.get(k) != v for k, v in CFG.items()):
        raise ValueError("Only unquantized fused L1/proprio baseline supported")
    if type(cfg.get("use_vla_cache")) is not bool or cfg.get("unnorm_key") not in stats:
        raise ValueError("Independent cache mode and normalization association required")
    if (
        config.get("use_fused_vision_backbone") is not True
        or image.get("use_fused_vision_backbone") is not True
        or tokenizer.get("tokenizer_class") != "LlamaTokenizer"
    ):
        raise ValueError("Unsupported checkpoint/processor/tokenizer branch")
    if attention not in ("sdpa", "eager"):
        raise ValueError("Independent supported attention implementation required")
    if (
        type(vision) is not tuple
        or len(vision) != 4
        or any(type(v) is not int or not 1 <= v <= 10000 for v in vision)
    ):
        raise ValueError("Explicit two vision dimensions and depths required")
    text = {**text_defaults, **config["text_config"]}
    hidden, count = text["hidden_size"], text["num_hidden_layers"]
    if type(hidden) is not int or hidden < 1 or type(count) is not int or not 1 <= count <= 128:
        raise ValueError("Unsupported independent language dimensions")
    fields = {
        "cfg": {k: cfg[k] for k in (*CFG, "use_vla_cache", "unnorm_key")},
        "model": {
            "llm_dim": hidden,
            "pad_token_id": config["pad_token_id"],
            "vocab_size": text["vocab_size"] - config["pad_to_multiple_of"],
            "norm_stats": stats,
        },
        "vision": {
            "num_images_in_input": 2,
            "use_fused_vision_backbone": True,
            "embed_dim": vision[0] + vision[1],
        },
        "projector": {
            "use_fused_vision_backbone": True,
            "vision_dim": vision[0] + vision[1],
            "llm_dim": hidden,
        },
        "proprio": {"llm_dim": hidden, "proprio_dim": 8},
        "head": {"action_dim": 7},
        "featurizer": {"embed_dim": vision[0]},
        "fused_featurizer": {"embed_dim": vision[1]},
        "model_config": {
            k: config[k]
            for k in (
                "use_fused_vision_backbone",
                "image_sizes",
                "timm_model_ids",
                "timm_override_act_layers",
                "pad_token_id",
                "pad_to_multiple_of",
                "n_action_bins",
            )
        },
        "text_config": {k: text[k] for k in TEXT_FIELDS},
        "language_config": {
            **{k: text[k] for k in TEXT_FIELDS},
            "_attn_implementation_internal": attention,
        },
        "image_processor": {k: image[k] for k in IMAGE_FIELDS},
        "tokenizer": {
            "_add_bos_token": tokenizer["add_bos_token"],
            "_add_eos_token": tokenizer["add_eos_token"],
            "legacy": tokenizer["legacy"],
            "model_max_length": tokenizer["model_max_length"],
            "padding_side": tokenizer["padding_side"],
            "truncation_side": tokenizer.get("truncation_side", "right"),
        },
    }
    _typed(fields)
    result = {
        "scope": "unwrapped fused OpenVLA L1/proprio required Python roles only",
        "fields": fields,
        "decoder_layers": count,
        "vision_blocks": list(vision[2:]),
        "attention_class": "LlamaSdpaAttention" if attention == "sdpa" else "LlamaAttention",
    }
    _contract(result)
    return result


def _class(value, name, *, generated_mixin=False):
    cls = type(value)
    if type.__getattribute__(cls, "__qualname__") != name:
        raise ValueError(f"Required runtime class mismatch: {name}")
    module = sys.modules.get(type.__getattribute__(cls, "__module__"))
    if type(module) is not ModuleType:
        raise ValueError("Actual Python class export/registry identity changed")
    exported = ModuleType.__getattribute__(module, "__dict__").get(name)
    if not generated_mixin:
        if exported is not cls:
            raise ValueError("Actual Python class export/registry identity changed")
        return None
    factory_module = sys.modules.get("transformers.models.auto.auto_factory")
    generation_module = sys.modules.get("transformers.generation.utils")
    factory = (
        None
        if type(factory_module) is not ModuleType
        else ModuleType.__getattribute__(factory_module, "__dict__").get(
            "add_generation_mixin_to_remote_model"
        )
    )
    mixin = (
        None
        if type(generation_module) is not ModuleType
        else ModuleType.__getattribute__(generation_module, "__dict__").get("GenerationMixin")
    )
    if (
        not isinstance(exported, type)
        or exported is cls
        or type(factory) is not FunctionType
        or not isinstance(mixin, type)
        or type.__getattribute__(cls, "__bases__") != (exported, mixin)
        or type.__getattribute__(cls, "__module__") != type.__getattribute__(exported, "__module__")
        or type.__getattribute__(cls, "__qualname__")
        != type.__getattribute__(exported, "__qualname__")
        or type(cls) is not type(exported)
    ):
        raise ValueError("Exact generated GenerationMixin model class required")
    generated_namespace = type.__getattribute__(cls, "__dict__")
    exported_namespace = type.__getattribute__(exported, "__dict__")
    if set(generated_namespace) != set(exported_namespace) or any(
        generated_namespace[key] is not value for key, value in exported_namespace.items()
    ):
        raise ValueError("Generated model class namespace differs from exported base")
    return factory


def _child(owner, name):
    children = _raw(owner).get("_modules")
    if type(children) not in (dict, OrderedDict) or name not in children or children[name] is None:
        raise ValueError(f"Missing raw registered component: {name}")
    return children[name]


def _attr(owner, name):
    data = _raw(owner)
    if name not in data:
        raise ValueError(f"Missing raw required field: {name}")
    return data[name]


def _function(owner, name):
    function = inspect.getattr_static(owner, name, None)
    if isinstance(function, (staticmethod, classmethod)):
        function = function.__func__
    if type(function) is not FunctionType:
        raise ValueError("Required Python method missing")
    for _ in range(16):
        wrapped = function.__dict__.get("__wrapped__")
        if wrapped is None:
            return function
        if type(wrapped) is not FunctionType:
            raise ValueError("Unsupported required method wrapper")
        function = wrapped
    raise ValueError("Required method wrapper budget exceeded")


def _vision_wrapper(owner, count):
    wrapper = _attr(owner, "forward")
    if (
        type(wrapper) is not FunctionType
        or not wrapper.__closure__
        or len(wrapper.__closure__) != 1
    ):
        raise ValueError("Original explicit vision wrapper required")
    partial = wrapper.__closure__[0].cell_contents
    if type(partial) is not functools.partial or type(partial.func) is not MethodType:
        raise ValueError("Required partial-bound vision intermediate-layer method")
    if (
        partial.func.__self__ is not owner
        or partial.func.__func__ is not inspect.getattr_static(owner, "get_intermediate_layers")
        or partial.args
        or _typed(partial.keywords) != _typed({"n": {count - 2}})
    ):
        raise ValueError("Independent vision selection/owner binding differs")


def resolve_roles(values, cfg, contract):
    _contract(contract)
    if (
        type(values) is not tuple
        or len(values) != 5
        or values[3] is not None
        or any(values[i] is None for i in (0, 1, 2, 4))
        or cfg is None
    ):
        raise ValueError("Original five-component L1 initialization tuple required")
    model, head, proprio, _, processor = values
    roles = {"cfg": cfg, "model": model, "head": head, "proprio": proprio, "processor": processor}
    for name in ("vision_backbone", "projector", "language_model"):
        role = {"vision_backbone": "vision", "language_model": "language"}.get(name, name)
        roles[role] = _child(model, name)
    roles["decoder"] = _child(roles["language"], "model")
    roles["layers"] = _child(roles["decoder"], "layers")
    for name in ("featurizer", "fused_featurizer"):
        roles[name] = _child(roles["vision"], name)
    for name in ("image_processor", "tokenizer"):
        roles[name] = _attr(processor, name)
    roles["model_config"] = _attr(model, "config")
    roles["text_config"] = _attr(roles["model_config"], "text_config")
    roles["language_config"] = _attr(roles["language"], "config")
    generated_factories = []
    for role, name in CLASSES.items():
        factory = _class(roles[role], name, generated_mixin=role == "model")
        if factory is not None:
            generated_factories.append(factory)
    expected_fields = contract["fields"]
    configurations = {}
    for role, expected in expected_fields.items():
        if type(expected) is not dict or not expected:
            raise ValueError("Required explicit field dictionary missing")
        actual = {name: _attr(roles[role], name) for name in expected}
        if _typed(actual) != _typed(expected):
            raise ValueError(f"Independent runtime field values differ: {role}")
        configurations[role] = roles[role], tuple((name,) for name in expected)
    # Expose no tensor/cache state. Only registered structure and explicit metadata.
    layer_map = _raw(roles["layers"])["_modules"]
    if list(layer_map) != [str(i) for i in range(contract["decoder_layers"])]:
        raise ValueError("Independent decoder layer count/order mismatch")
    global_slots = []
    libraries = {
        "provider": resolve_roles,
        "reader": PrismaticRuntimeWitness,
        "field_literal": _typed,
    }
    for index, factory in enumerate(generated_factories):
        libraries[f"generated-class-factory:{index}"] = factory
    for name, value in roles.items():
        for base in type(value).__mro__:
            if base is object:
                continue
            for method, function in type.__getattribute__(base, "__dict__").items():
                if isinstance(function, (staticmethod, classmethod)):
                    function = function.__func__
                if type(function) is FunctionType:
                    libraries[f"method:{name}:{base.__module__}.{base.__qualname__}:{method}"] = (
                        function
                    )
    for layer in layer_map.values():
        _class(layer, "LlamaDecoderLayer")
        _class(_child(layer, "self_attn"), contract["attention_class"])
    for role, count in zip(
        ("featurizer", "fused_featurizer"), contract["vision_blocks"], strict=True
    ):
        blocks = _raw(_child(roles[role], "blocks"))["_modules"]
        if list(blocks) != [str(i) for i in range(count)]:
            raise ValueError("Independent vision block count/order mismatch")
        _vision_wrapper(roles[role], count)
    action_blocks = _raw(_child(_child(head, "model"), "mlp_resnet_blocks"))["_modules"]
    if list(action_blocks) != ["0", "1"]:
        raise ValueError("Required action residual blocks differ")
    for owner, method, names in (
        (roles["decoder"], "forward", ("Cache", "DynamicCache")),
        (_child(layer_map["0"], "self_attn"), "forward", ("apply_rotary_pos_emb", "repeat_kv")),
    ):
        namespace = _function(owner, method).__globals__
        for name in names:
            if name not in namespace or not isinstance(namespace[name], (FunctionType, type)):
                raise ValueError(f"Required actual loaded Python global missing: {name}")
            libraries[f"global:{name}"] = namespace[name]
            global_slots.append((namespace, name, namespace[name]))
            if isinstance(namespace[name], type):
                for base in namespace[name].__mro__:
                    if base is object:
                        continue
                    for method_name, function in type.__getattribute__(base, "__dict__").items():
                        if isinstance(function, (staticmethod, classmethod)):
                            function = function.__func__
                        if type(function) is FunctionType:
                            libraries[f"global-method:{name}:{base.__qualname__}:{method_name}"] = (
                                function
                            )
    backend = _attr(roles["tokenizer"], "_tokenizer")
    if backend is None:
        raise ValueError("Actual tokenizer backend identity missing")
    return roles, configurations, libraries, global_slots, backend


class PrismaticRuntimeWitness:
    def __init__(self, contract, expected_sources, *, generated_bindings=()):
        _contract(contract)
        if type(expected_sources) is not dict or not expected_sources:
            raise ValueError("Independent complete runtime source pins required")
        for path, digest in expected_sources.items():
            if file_pin(Path(path), Path(path).parent)["sha256"] != digest:
                raise ValueError("Independent runtime source changed before observation")
        self._contract = copy.deepcopy(contract)
        self._sources = dict(expected_sources)
        self._generated_bindings = generated_bindings
        self._graph = None
        self._identities = None
        self._methods = None
        self._reader_bindings = _inspect_callables(
            (
                PrismaticRuntimeWitness.read,
                resolve_roles,
                _class,
                _child,
                _attr,
                _function,
                _contract,
                _vision_wrapper,
            )
        )[1]
        self.closed = False
        self.valid = True
        self.errors = []

    def read(self, values, cfg):
        if self.closed or not self.valid:
            raise ValueError("Required-role reader is closed/invalid")
        graph = None
        try:
            if not _same_bindings(
                self._reader_bindings,
                _inspect_callables(
                    (
                        PrismaticRuntimeWitness.read,
                        resolve_roles,
                        _class,
                        _child,
                        _attr,
                        _function,
                        _contract,
                        _vision_wrapper,
                    )
                )[1],
            ):
                raise ValueError("Required-role reader callable/code binding changed")
            roles, configurations, libraries, slots, backend = resolve_roles(
                values, cfg, self._contract
            )
            identities = [(value, type(value)) for value in roles.values()]
            identities += [(ns, value) for ns, _, value in slots]
            identities += [(backend, type(backend))]
            methods = _inspect_callables(
                libraries.values(), generated_bindings=self._generated_bindings
            )[1]
            if self._identities is not None and (
                not _same_bindings(self._identities, identities)
                or not _same_bindings(self._methods, methods)
            ):
                raise ValueError("Required component/global/method identity changed")
            graph = capture_runtime_graph(
                roles,
                enabled=True,
                configurations=configurations,
                libraries=libraries,
                generated_bindings=self._generated_bindings,
            )
            record = graph.validate()
            sources = record["source_pins"]
            sources.update(callable_source_pins(PrismaticRuntimeWitness, resolve_roles, _typed))
            if sources != self._sources:
                missing = sorted(set(self._sources) - set(sources))
                unexpected = sorted(set(sources) - set(self._sources))
                raise ValueError(
                    "Actual required-role source set differs from independent reference; "
                    f"missing={missing!r}; unexpected={unexpected!r}"
                )
            if self._graph is not None:
                if self._graph.validate() != record:
                    raise ValueError("Required graph identity/metadata changed")
                graph.close()
            else:
                self._graph = graph
                self._identities, self._methods = identities, methods
            return dict(sources)
        except BaseException as error:
            if graph is not None and graph is not self._graph:
                graph.close()
            self.valid = False
            self.errors.append(type(error).__name__)
            raise

    def summary(self):
        return copy.deepcopy(
            {
                "scope": "required Prismatic Python structure/config/global identity only",
                "closed": self.closed,
                "valid": self.valid,
                "errors": self.errors,
                "required_python_roles_bound": self._graph is not None,
                "graph": self._graph.summary() if self._graph is not None else None,
                "tokenizer_backend_state_verified": False,
                "native_implementation_verified": False,
                "loaded_weight_state_verified": False,
                "checkpoint_consumption_verified": False,
                "full_backend_verified": False,
                "gpu_launch_authorized": False,
                "stage1_exit_certified": False,
            }
        )

    def close(self):
        if self._graph is not None:
            self._graph.close()
        self._identities = None
        self._methods = None
        self._generated_bindings = ()
        self._reader_bindings = None
        self.closed = True


def capture_prismatic_runtime(contract=None, expected_sources=None, *, enabled=False):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Required-role observation needs explicit boolean opt-in")
    return PrismaticRuntimeWitness(contract, expected_sources)
