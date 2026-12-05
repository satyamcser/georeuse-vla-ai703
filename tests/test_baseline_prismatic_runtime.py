import copy
import functools
import random
import sys
import unittest
from types import ModuleType
from unittest import mock

from georeuse.experiments import baseline_prismatic_runtime as runtime
from georeuse.experiments.baseline_runtime_graph import capture_runtime_graph


class FixtureModule:
    def __init__(self, **fields):
        self._modules = {}
        self.__dict__.update(fields)

    def forward(self, *args, **kwargs):
        raise AssertionError("Provider must never call a model/processor method")

    def get_intermediate_layers(self, *args, **kwargs):
        raise AssertionError("Provider must never call a vision method")


class OpenVLAForActionPrediction(FixtureModule):
    pass


class GenerationMixin:
    pass


def add_generation_mixin_to_remote_model(model_class):
    return type(model_class.__name__, (model_class, GenerationMixin), {**model_class.__dict__})


class L1RegressionActionHead(FixtureModule):
    pass


class ProprioProjector(FixtureModule):
    pass


class PrismaticProcessor(FixtureModule):
    pass


class PrismaticVisionBackbone(FixtureModule):
    pass


class PrismaticProjector(FixtureModule):
    pass


class LlamaForCausalLM(FixtureModule):
    pass


class LlamaModel(FixtureModule):
    pass


class ModuleList(FixtureModule):
    pass


class VisionTransformer(FixtureModule):
    pass


class PrismaticImageProcessor(FixtureModule):
    pass


class LlamaTokenizerFast(FixtureModule):
    pass


class OpenVLAConfig(FixtureModule):
    pass


class LlamaConfig(FixtureModule):
    pass


class LlamaDecoderLayer(FixtureModule):
    pass


class LlamaSdpaAttention(FixtureModule):
    pass


class LlamaAttention(FixtureModule):
    pass


class Cache:
    pass


class DynamicCache(Cache):
    pass


def apply_rotary_pos_emb(*args):
    raise AssertionError("Provider called an attention helper")


def repeat_kv(*args):
    raise AssertionError("Provider called an attention helper")


def unpack_fixture(function):
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)

    return wrapper


def independent_contract():
    text = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 16,
        "pad_token_id": 8,
        "max_position_embeddings": 32,
        "head_dim": 4,
        "rope_theta": 10000.0,
        "rope_scaling": None,
        "use_cache": True,
    }
    config = {
        "use_fused_vision_backbone": True,
        "text_config": {"vocab_size": 16},
        "pad_token_id": 8,
        "pad_to_multiple_of": 8,
        "n_action_bins": 256,
        "image_sizes": [16, 16],
        "timm_model_ids": ["fixture-a", "fixture-b"],
        "timm_override_act_layers": [None, None],
    }
    image = {
        "use_fused_vision_backbone": True,
        "image_resize_strategy": "resize-naive",
        "input_sizes": [[3, 16, 16], [3, 16, 16]],
        "interpolations": ["bicubic", "bicubic"],
        "means": [[0.5] * 3] * 2,
        "stds": [[0.5] * 3] * 2,
        "tvf_resize_params": [{"size": [16, 16]}] * 2,
        "tvf_crop_params": [{"output_size": [16, 16]}] * 2,
        "tvf_normalize_params": [{"inplace": False}] * 2,
        "tvf_do_letterbox": False,
        "tvf_letterbox_fill": None,
    }
    tokenizer = {
        "tokenizer_class": "LlamaTokenizer",
        "add_bos_token": True,
        "add_eos_token": False,
        "legacy": False,
        "model_max_length": 32,
        "padding_side": "right",
    }
    cfg = {**runtime.CFG, "use_vla_cache": True, "unnorm_key": "fixture"}
    stats = {"fixture": {"action": {"q01": [-1.0] * 7, "q99": [1.0] * 7}}}
    return runtime.layout_contract(
        config,
        image,
        tokenizer,
        stats,
        text_defaults=text,
        vision=(4, 5, 2, 3),
        cfg=cfg,
        attention="sdpa",
    )


def fixture(contract=None):
    contract = independent_contract() if contract is None else contract
    fields = contract["fields"]
    roles = {"cfg": FixtureModule(**copy.deepcopy(fields["cfg"]))}
    for role, name in runtime.CLASSES.items():
        cls = globals()[name]
        if role == "model":
            cls = add_generation_mixin_to_remote_model(cls)
        roles[role] = cls(**copy.deepcopy(fields.get(role, {})))
    roles["model"]._modules = {
        "vision_backbone": roles["vision"],
        "projector": roles["projector"],
        "language_model": roles["language"],
    }
    roles["vision"]._modules = {
        "featurizer": roles["featurizer"],
        "fused_featurizer": roles["fused_featurizer"],
    }
    roles["language"]._modules = {"model": roles["decoder"]}
    roles["decoder"]._modules = {"layers": roles["layers"]}
    for i in range(contract["decoder_layers"]):
        layer = LlamaDecoderLayer()
        layer._modules["self_attn"] = globals()[contract["attention_class"]]()
        roles["layers"]._modules[str(i)] = layer
    for role, count in zip(
        ("featurizer", "fused_featurizer"), contract["vision_blocks"], strict=True
    ):
        blocks = FixtureModule()
        blocks._modules = {str(i): FixtureModule() for i in range(count)}
        roles[role]._modules["blocks"] = blocks
        roles[role].forward = unpack_fixture(
            functools.partial(roles[role].get_intermediate_layers, n={count - 2})
        )
    residual = FixtureModule()
    residual._modules = {"0": FixtureModule(), "1": FixtureModule()}
    head_model = FixtureModule()
    head_model._modules["mlp_resnet_blocks"] = residual
    roles["head"]._modules["model"] = head_model
    roles["model"].config = roles["model_config"]
    roles["model_config"].text_config = roles["text_config"]
    roles["language"].config = roles["language_config"]
    roles["processor"].image_processor = roles["image_processor"]
    roles["processor"].tokenizer = roles["tokenizer"]
    roles["tokenizer"]._tokenizer = object()
    values = (roles["model"], roles["head"], roles["proprio"], None, roles["processor"])
    return values, roles["cfg"], roles, contract


def source_reference(values, cfg, contract):
    roles, fields, libraries, _, _ = runtime.resolve_roles(values, cfg, contract)
    graph = capture_runtime_graph(roles, enabled=True, configurations=fields, libraries=libraries)
    try:
        pins = graph.validate()["source_pins"]
        pins.update(
            runtime.callable_source_pins(
                runtime.PrismaticRuntimeWitness, runtime.resolve_roles, runtime._typed
            )
        )
        return pins
    finally:
        graph.close()


def observe(values, cfg, contract):
    return runtime.capture_prismatic_runtime(
        contract, source_reference(values, cfg, contract), enabled=True
    )


class PrismaticRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prior_factory = sys.modules.get("transformers.models.auto.auto_factory")
        cls._prior_generation = sys.modules.get("transformers.generation.utils")
        factory_module = ModuleType("transformers.models.auto.auto_factory")
        factory_module.__file__ = __file__
        factory_module.add_generation_mixin_to_remote_model = add_generation_mixin_to_remote_model
        generation_module = ModuleType("transformers.generation.utils")
        generation_module.__file__ = __file__
        generation_module.GenerationMixin = GenerationMixin
        sys.modules[factory_module.__name__] = factory_module
        sys.modules[generation_module.__name__] = generation_module

    @classmethod
    def tearDownClass(cls):
        for name, prior in (
            ("transformers.models.auto.auto_factory", cls._prior_factory),
            ("transformers.generation.utils", cls._prior_generation),
        ):
            if prior is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior

    def test_disabled_inputs_uninspected_and_strict_boolean(self):
        class Poison:
            def __getattribute__(self, name):
                raise AssertionError("Disabled provider inspected inputs")

        for enabled in (False, None):
            self.assertIsNone(
                runtime.capture_prismatic_runtime(Poison(), Poison(), enabled=enabled)
            )
        for enabled in (0, 1, [], "True"):
            with self.assertRaises(ValueError):
                runtime.capture_prismatic_runtime(enabled=enabled)

    def test_original_components_configuration_rng_and_no_methods(self):
        values, cfg, roles, contract = fixture()
        before, rng = copy.deepcopy(cfg.__dict__), random.getstate()
        witness = observe(values, cfg, contract)
        try:
            first = witness.read(values, cfg)
            self.assertEqual(witness.read(values, cfg), first)
            self.assertEqual(cfg.__dict__, before)
            self.assertEqual(random.getstate(), rng)
            self.assertIs(values[0], roles["model"])
            record = witness.summary()
            self.assertTrue(record["required_python_roles_bound"])
            for name in (
                "tokenizer_backend_state_verified",
                "native_implementation_verified",
                "loaded_weight_state_verified",
                "checkpoint_consumption_verified",
                "full_backend_verified",
                "gpu_launch_authorized",
                "stage1_exit_certified",
            ):
                self.assertFalse(record[name])
        finally:
            witness.close()

    def test_contract_and_source_reference_required(self):
        values, cfg, _, contract = fixture()
        with self.assertRaises(ValueError):
            runtime.capture_prismatic_runtime(contract, {}, enabled=True)
        pins = source_reference(values, cfg, contract)
        pins.pop(next(iter(pins)))
        witness = runtime.capture_prismatic_runtime(contract, pins, enabled=True)
        try:
            with self.assertRaises(ValueError):
                witness.read(values, cfg)
            self.assertFalse(witness.summary()["valid"])
            self.assertFalse(witness.summary()["required_python_roles_bound"])
        finally:
            witness.close()

    def test_omitted_required_fields_and_unknown_fields_reject(self):
        for role in runtime.FIELD_NAMES:
            contract = independent_contract()
            contract["fields"][role].pop(next(iter(contract["fields"][role])))
            with self.subTest(role=role), self.assertRaises(ValueError):
                runtime.capture_prismatic_runtime(contract, {__file__: "unused"}, enabled=True)
        contract = independent_contract()
        contract["fields"]["model"]["unknown"] = 1
        with self.assertRaises(ValueError):
            runtime.capture_prismatic_runtime(contract, {__file__: "unused"}, enabled=True)

    def test_unsupported_condition_configuration_rejects(self):
        for field in ("use_film", "use_diffusion", "load_in_8bit", "load_in_4bit"):
            contract = independent_contract()
            contract["fields"]["cfg"][field] = True
            with self.subTest(field=field), self.assertRaises(ValueError):
                runtime.capture_prismatic_runtime(contract, {__file__: "unused"}, enabled=True)

    def test_component_tuple_and_missing_roots_reject(self):
        values, cfg, _, contract = fixture()
        for broken in (
            list(values),
            values[:-1],
            (*values[:3], object(), values[4]),
            (None, *values[1:]),
        ):
            with self.subTest(broken=broken), self.assertRaises((ValueError, TypeError)):
                runtime.resolve_roles(broken, cfg, contract)

    def test_wrong_class_and_registry_replacement_reject(self):
        values, cfg, roles, contract = fixture()
        roles["model"]._modules["projector"] = FixtureModule()
        with self.assertRaises(ValueError):
            runtime.resolve_roles(values, cfg, contract)
        values, cfg, _, contract = fixture()
        foreign = ModuleType(__name__)
        with mock.patch.dict(sys.modules, {__name__: foreign}):
            with self.assertRaises(ValueError):
                runtime.resolve_roles(values, cfg, contract)
            self.assertIs(sys.modules[__name__], foreign)

    def test_generated_model_class_requires_exact_factory_shape(self):
        values, cfg, roles, contract = fixture()
        exported = OpenVLAForActionPrediction
        for generated in (
            type(exported.__name__, (exported,), {**exported.__dict__}),
            type(exported.__name__, (exported, GenerationMixin), {**exported.__dict__, "x": 1}),
        ):
            roles["model"] = generated(**copy.deepcopy(contract["fields"]["model"]))
            roles["model"]._modules = values[0]._modules
            roles["model"].config = values[0].config
            broken = (roles["model"], *values[1:])
            with self.subTest(bases=generated.__bases__), self.assertRaises(ValueError):
                runtime.resolve_roles(broken, cfg, contract)

    def test_raw_lookup_never_calls_property(self):
        values, cfg, roles, contract = fixture()
        del roles["processor"].image_processor
        calls = []
        with mock.patch.object(
            PrismaticProcessor,
            "image_processor",
            property(lambda value: calls.append(value)),
            create=True,
        ):
            with self.assertRaises(ValueError):
                runtime.resolve_roles(values, cfg, contract)
        self.assertEqual(calls, [])

    def test_field_type_and_value_mismatch_reject(self):
        values, cfg, roles, contract = fixture()
        for value in (True, 9, "8"):
            roles["model"].llm_dim = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                runtime.resolve_roles(values, cfg, contract)

    def test_decoder_vision_and_action_order_denominators_reject(self):
        for target in ("decoder", "vision", "head"):
            values, cfg, roles, contract = fixture()
            if target == "decoder":
                children = roles["layers"]._modules
            elif target == "vision":
                children = roles["featurizer"]._modules["blocks"]._modules
            else:
                children = roles["head"]._modules["model"]._modules["mlp_resnet_blocks"]._modules
            children.pop(next(iter(children)))
            with self.subTest(target=target), self.assertRaises(ValueError):
                runtime.resolve_roles(values, cfg, contract)

    def test_attention_branch_mismatch_rejects(self):
        values, cfg, roles, contract = fixture()
        roles["layers"]._modules["0"]._modules["self_attn"] = LlamaAttention()
        with self.assertRaises(ValueError):
            runtime.resolve_roles(values, cfg, contract)

    def test_vision_wrapper_selection_and_bound_owner_reject(self):
        for mode in ("missing", "n", "owner"):
            values, cfg, roles, contract = fixture()
            owner = roles["featurizer"]
            if mode == "missing":
                del owner.forward
            elif mode == "n":
                owner.forward = unpack_fixture(
                    functools.partial(owner.get_intermediate_layers, n={99})
                )
            else:
                owner.forward = unpack_fixture(
                    functools.partial(roles["fused_featurizer"].get_intermediate_layers, n={0})
                )
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                runtime.resolve_roles(values, cfg, contract)

    def test_same_file_helper_code_mutation_rejects_without_execution(self):
        values, cfg, _, contract = fixture()
        witness = observe(values, cfg, contract)
        witness.read(values, cfg)

        def foreign(value, name):
            raise AssertionError("Provider called foreign raw helper")

        original = runtime._attr.__code__
        runtime._attr.__code__ = foreign.__code__
        try:
            with self.assertRaises(ValueError):
                witness.read(values, cfg)
            self.assertIs(runtime._attr.__code__, foreign.__code__)
        finally:
            runtime._attr.__code__ = original
            witness.close()

    def test_source_set_failure_reports_missing_and_unexpected_paths(self):
        values, cfg, _, contract = fixture()
        witness = observe(values, cfg, contract)
        try:
            expected = next(iter(witness._sources))
            witness._sources.pop(expected)
            with self.assertRaisesRegex(ValueError, r"missing=\[\].*unexpected=.*"):
                witness.read(values, cfg)
        finally:
            witness.close()

    def test_tensor_like_configuration_rejected_without_equality_or_conversion(self):
        class Poison:
            def __eq__(self, other):
                raise AssertionError("Provider compared an opaque tensor-like object")

            def __str__(self):
                raise AssertionError("Provider converted an opaque tensor-like object")

        values, cfg, roles, contract = fixture()
        roles["model"].llm_dim = Poison()
        with self.assertRaises(ValueError):
            runtime.resolve_roles(values, cfg, contract)

    def test_same_class_new_root_after_observation_rejects_without_repair(self):
        values, cfg, roles, contract = fixture()
        witness = observe(values, cfg, contract)
        try:
            witness.read(values, cfg)
            replacement = ProprioProjector(**copy.deepcopy(contract["fields"]["proprio"]))
            broken = (values[0], values[1], replacement, values[3], values[4])
            with self.assertRaises(ValueError):
                witness.read(broken, cfg)
            self.assertIs(broken[2], replacement)
            self.assertIs(roles["proprio"], values[2])
            with self.assertRaises(ValueError):
                witness.read(values, cfg)
        finally:
            witness.close()

    def test_raw_backend_identity_replacement_rejects_no_state_proof(self):
        values, cfg, roles, contract = fixture()
        witness = observe(values, cfg, contract)
        try:
            witness.read(values, cfg)
            foreign = object()
            roles["tokenizer"]._tokenizer = foreign
            with self.assertRaises(ValueError):
                witness.read(values, cfg)
            self.assertIs(roles["tokenizer"]._tokenizer, foreign)
        finally:
            witness.close()

    def test_global_helper_rebinding_rejects_no_foreign_repair(self):
        values, cfg, _, contract = fixture()
        witness = observe(values, cfg, contract)
        try:
            witness.read(values, cfg)

            def foreign(*args):
                raise AssertionError("Observer invoked foreign helper")

            with mock.patch.dict(FixtureModule.forward.__globals__, {"repeat_kv": foreign}):
                with self.assertRaises(ValueError):
                    witness.read(values, cfg)
                self.assertIs(FixtureModule.forward.__globals__["repeat_kv"], foreign)
        finally:
            witness.close()

    def test_partial_capture_failure_closes_owned_graph(self):
        values, cfg, _, contract = fixture()
        witness = observe(values, cfg, contract)
        original = runtime.capture_runtime_graph
        owned = []

        def capture(*args, **kwargs):
            graph = original(*args, **kwargs)
            owned.append(graph)
            graph.validate = lambda: (_ for _ in ()).throw(ValueError("fake diagnostic failure"))
            return graph

        with mock.patch.object(runtime, "capture_runtime_graph", capture):
            with self.assertRaises(ValueError):
                witness.read(values, cfg)
        self.assertTrue(owned[0].closed)
        witness.close()

    def test_private_summary_contract_and_closed_reference_release(self):
        values, cfg, _, contract = fixture()
        witness = observe(values, cfg, contract)
        contract["fields"]["head"]["action_dim"] = 99
        witness.read(values, cfg)
        summary = witness.summary()
        summary["errors"].append("foreign")
        self.assertEqual(witness.summary()["errors"], [])
        witness.close()
        witness.close()
        self.assertIsNone(witness._identities)
        self.assertIsNone(witness._methods)
        self.assertIsNone(witness._graph._inputs)
        with self.assertRaises(ValueError):
            witness.read(values, cfg)


if __name__ == "__main__":
    unittest.main()
