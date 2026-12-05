import copy
import hashlib
import inspect
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
llama = pytest.importorskip("transformers.models.llama.modeling_llama")
from transformers import LlamaConfig  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

from georeuse.experiments.cache_slot_trace import CACHE_SHA, LLAMA_SHA  # noqa: E402
from georeuse.experiments.isolated_decoder_reference import IsolatedDecoderReference  # noqa: E402

pytestmark = pytest.mark.skipif(
    hashlib.sha256(Path(inspect.getfile(llama.LlamaModel)).read_bytes()).hexdigest() != LLAMA_SHA
    or hashlib.sha256(Path(inspect.getfile(DynamicCache)).read_bytes()).hexdigest() != CACHE_SHA,
    reason="requires captured patched decoder/cache",
)


@pytest.fixture(params=["eager", "sdpa"])
def model(request):
    config = LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    config._attn_implementation = request.param
    config.proportion_attn_var = [0.5] * 12
    config.reusable_patches = torch.tensor([1, 3])
    return llama.LlamaModel(config).eval()


def tensors(module):
    return tuple(module.parameters()) + tuple(module.buffers())


def snapshot(model):
    return [(tensor, tensor.detach().clone()) for tensor in tensors(model)]


def unchanged(saved):
    for tensor, values in saved:
        assert torch.equal(tensor, values)


def mask_for(model, hidden, positions, length):
    return model._update_causal_mask(torch.ones(1, length), hidden, positions, 0, True)


def native_prefix(model, hidden):
    cache = DynamicCache()
    positions = torch.arange(hidden.shape[1])
    mask = mask_for(model, hidden, positions, hidden.shape[1])
    results = []
    for layer in model.layers[:3]:
        hidden = layer(
            hidden,
            attention_mask=mask,
            position_ids=positions.unsqueeze(0),
            past_key_value=cache,
            output_attentions=True,
            use_cache=True,
            cache_position=positions,
        )[0]
        results.append(hidden.detach().clone())
    return results, cache


def test_full_fresh_matches_native_layers_no_top_forward_cuda_or_counter_mutation(model):
    hidden = torch.randn(1, 8, 16)
    expected, expected_cache = native_prefix(model, hidden.clone())
    saved, config = snapshot(model), copy.deepcopy(vars(model.config))
    rng, python_rng, numpy_rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    with (
        patch.object(model, "forward", side_effect=AssertionError("top-level forbidden")),
        patch.object(torch.cuda, "Event", side_effect=AssertionError("CUDA forbidden")),
    ):
        reference = IsolatedDecoderReference(model)
        result = reference.full_fresh_prefix(hidden, torch.ones(1, 8))
    for row, values in zip(result["layers"], expected, strict=True):
        torch.testing.assert_close(row["hidden_states"], values, rtol=0, atol=0)
    for actual, expected in zip(result["cache"], expected_cache, strict=True):
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
    unchanged(saved)
    assert model.all_FLOPs == model.total_cuda_time == model.num_forward == 0
    assert vars(model.config).keys() == config.keys()
    assert torch.equal(model.config.reusable_patches, config["reusable_patches"])
    assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    assert result["conditioning"] == "full_fresh_unpruned_prefix"
    assert not result["full_model_or_action_reference"]
    assert reference.config is not model.config
    assert not (
        {t.untyped_storage().data_ptr() for t in tensors(model)}
        & {t.untyped_storage().data_ptr() for t in tensors(reference.layers)}
    )


def test_conditioned_actual_layer_equivalence_cache_storage_and_old_slots(model):
    reference = IsolatedDecoderReference(model)
    fresh = reference.full_fresh_prefix(torch.randn(1, 8, 16), torch.ones(1, 8))
    old_cache = fresh["cache"]
    before = [(k.clone(), v.clone()) for k, v in old_cache]
    identities = [(k, v) for k, v in old_cache]
    seen = old_cache._seen_tokens
    positions, hidden = torch.tensor([0, 2, 5, 7]), torch.randn(1, 4, 16)
    mask = mask_for(model, hidden, positions, 8)
    expected_cache = DynamicCache.from_legacy_cache(
        tuple((k.clone(), v.clone()) for k, v in old_cache)
    )
    expected = model.layers[2](
        hidden,
        attention_mask=mask,
        position_ids=positions.unsqueeze(0),
        past_key_value=expected_cache,
        output_attentions=True,
        use_cache=True,
        cache_position=positions,
    )[0]
    result = reference.cache_conditioned_layer(2, hidden, positions, mask, old_cache)
    torch.testing.assert_close(result["hidden_states"], expected, rtol=0, atol=0)
    for index, ((key, value), (bkey, bvalue), (ikey, ivalue)) in enumerate(
        zip(old_cache, before, identities, strict=True)
    ):
        assert key is ikey and value is ivalue
        assert torch.equal(key, bkey) and torch.equal(value, bvalue)
        for private, source in zip(result["cache"][index], (key, value), strict=True):
            assert private.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
        if index == 2:
            assert torch.equal(
                result["cache"][index][0][:, :, [1, 3, 4, 6]], key[:, :, [1, 3, 4, 6]]
            )
    assert old_cache._seen_tokens == seen
    assert result["conditioning"].startswith("cache_conditioned")


@pytest.mark.parametrize("hook", ["instance", "registered", "cache"])
def test_active_hooks_rejected_without_ownership_changes(model, hook):
    if hook == "instance":
        model.layers[0].forward = model.layers[0].forward
    elif hook == "registered":
        model.layers[0].register_forward_hook(lambda *args: None)
    else:
        with patch.object(DynamicCache, "update", lambda *args: None):
            with pytest.raises(ValueError, match="hook"):
                IsolatedDecoderReference(model)
        return
    with pytest.raises(ValueError, match="hook"):
        IsolatedDecoderReference(model)


@pytest.mark.parametrize("change", ["training", "checkpoint", "pruning", "rope", "static"])
def test_unsupported_model_contracts_fail_closed(model, change):
    if change == "training":
        model.train()
    elif change == "checkpoint":
        model.gradient_checkpointing = True
    elif change == "pruning":
        model.pruning_loc[0] = 1
    elif change == "rope":
        model.config.rope_scaling = {"type": "linear", "factor": 2.0}
    else:
        model.layers[0].self_attn.past_key_value = None
    with pytest.raises(ValueError):
        IsolatedDecoderReference(model)


@pytest.mark.parametrize("positions", [[1], [2, 2], [3, 1], [-1, 2], [0, 8]])
def test_bad_actual_positions_and_single_append_branch_rejected(model, positions):
    reference = IsolatedDecoderReference(model)
    cache = reference.full_fresh_prefix(torch.randn(1, 8, 16), torch.ones(1, 8))["cache"]
    hidden = torch.randn(1, len(positions), 16)
    with pytest.raises(ValueError):
        reference.cache_conditioned_layer(
            2, hidden, torch.tensor(positions), torch.zeros(1, 1, len(positions), 8), cache
        )


def test_failure_private_mutations_and_rng_restored_no_original_state_change(model):
    reference = IsolatedDecoderReference(model)
    saved = snapshot(model)
    hidden, rng = torch.randn(1, 8, 16), torch.get_rng_state()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()

    def failing(*args, **kwargs):
        torch.rand(3)
        random.random()
        np.random.rand(3)
        reference.layers[0].self_attn.q_proj.weight.add_(1)
        raise RuntimeError("private failure")

    with (
        patch.object(reference.layers[0], "forward", failing),
        pytest.raises(RuntimeError, match="private failure"),
    ):
        reference.full_fresh_prefix(hidden, torch.ones(1, 8))
    unchanged(saved)
    assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    with pytest.raises(ValueError, match="invalidated"):
        reference.full_fresh_prefix(hidden, torch.ones(1, 8))


def test_invalid_inputs_masks_cache_shapes_and_late_global_hook(model):
    reference = IsolatedDecoderReference(model)
    hidden = torch.randn(1, 8, 16)
    for bad in (hidden.double(), hidden.expand(2, -1, -1), hidden * float("nan")):
        with pytest.raises(ValueError):
            reference.full_fresh_prefix(bad, torch.ones(1, 8))
    with pytest.raises(ValueError, match="unpadded"):
        reference.full_fresh_prefix(hidden, torch.zeros(1, 8))
    cache = reference.full_fresh_prefix(hidden, torch.ones(1, 8))["cache"]
    if model.config._attn_implementation == "eager":
        with pytest.raises(ValueError, match="mask"):
            reference.cache_conditioned_layer(2, hidden[:, :2], torch.tensor([0, 2]), None, cache)
    with pytest.raises(ValueError, match="mask"):
        reference.cache_conditioned_layer(
            2, hidden[:, :2], torch.tensor([0, 2]), torch.zeros(1, 1, 2, 7), cache
        )
    with pytest.raises(ValueError, match="prefix"):
        reference.cache_conditioned_layer(
            2, hidden[:, :2], torch.tensor([0, 2]), torch.zeros(1, 1, 2, 8), tuple(cache)[:1]
        )
    with (
        patch.object(DynamicCache, "update", lambda *args: None),
        pytest.raises(ValueError, match="hook"),
    ):
        reference.full_fresh_prefix(hidden, torch.ones(1, 8))


def test_global_hook_rejected_and_forward_values_never_mutated(model):
    reference = IsolatedDecoderReference(model)
    hidden, mask = torch.randn(1, 8, 16), torch.ones(1, 8)
    values = hidden.clone(), mask.clone()
    reference.full_fresh_prefix(hidden, mask)
    assert torch.equal(hidden, values[0]) and torch.equal(mask, values[1])
    handle = torch.nn.modules.module.register_module_forward_hook(lambda *args: None)
    try:
        with pytest.raises(ValueError, match="global"):
            reference.full_fresh_prefix(hidden, mask)
    finally:
        handle.remove()


def test_reference_allocation_budget_rejects_before_copy(model):
    with (
        patch("copy.deepcopy", side_effect=AssertionError("allocation forbidden")),
        pytest.raises(ValueError, match="budget"),
    ):
        IsolatedDecoderReference(model, max_parameter_bytes=1)
