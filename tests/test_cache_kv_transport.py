import pytest
import torch

from georeuse.cache import CacheTokenMove, apply_dynamic_cache_token_transport


class FakeDynamicCache:
    def __init__(self) -> None:
        key_layer = torch.arange(5, dtype=torch.float32).view(1, 1, 5, 1)
        value_layer = (100 + torch.arange(5, dtype=torch.float32)).view(1, 1, 5, 1)
        self.key_cache = [key_layer.clone(), (10 + key_layer).clone()]
        self.value_cache = [value_layer.clone(), (10 + value_layer).clone()]


def test_apply_dynamic_cache_token_transport_copies_source_to_target_each_layer() -> None:
    cache = FakeDynamicCache()

    summary = apply_dynamic_cache_token_transport(
        cache,
        [CacheTokenMove(source_token_id=1, target_token_id=3)],
    )

    assert summary.requested_move_count == 1
    assert summary.applied_move_count == 1
    assert summary.layer_count == 2
    assert cache.key_cache[0][0, 0, 3, 0].item() == 1.0
    assert cache.value_cache[0][0, 0, 3, 0].item() == 101.0
    assert cache.key_cache[1][0, 0, 3, 0].item() == 11.0
    assert cache.value_cache[1][0, 0, 3, 0].item() == 111.0


def test_apply_dynamic_cache_token_transport_can_skip_early_layers() -> None:
    cache = FakeDynamicCache()

    summary = apply_dynamic_cache_token_transport(
        cache,
        [CacheTokenMove(source_token_id=1, target_token_id=3)],
        start_layer_idx=1,
    )

    assert summary.requested_move_count == 1
    assert summary.applied_move_count == 1
    assert summary.layer_count == 1
    assert summary.start_layer_idx == 1
    assert cache.key_cache[0][0, 0, 3, 0].item() == 3.0
    assert cache.value_cache[0][0, 0, 3, 0].item() == 103.0
    assert cache.key_cache[1][0, 0, 3, 0].item() == 11.0
    assert cache.value_cache[1][0, 0, 3, 0].item() == 111.0


def test_apply_dynamic_cache_token_transport_uses_original_source_snapshot() -> None:
    cache = FakeDynamicCache()

    apply_dynamic_cache_token_transport(
        cache,
        [
            CacheTokenMove(source_token_id=1, target_token_id=2),
            CacheTokenMove(source_token_id=2, target_token_id=3),
        ],
    )

    assert cache.key_cache[0][0, 0, 2, 0].item() == 1.0
    assert cache.key_cache[0][0, 0, 3, 0].item() == 2.0


def test_apply_dynamic_cache_token_transport_rejects_invalid_start_layer() -> None:
    cache = FakeDynamicCache()

    with pytest.raises(ValueError, match="non-negative"):
        apply_dynamic_cache_token_transport(
            cache,
            [CacheTokenMove(source_token_id=1, target_token_id=3)],
            start_layer_idx=-1,
        )
    with pytest.raises(ValueError, match="exceeds cache layer count"):
        apply_dynamic_cache_token_transport(
            cache,
            [CacheTokenMove(source_token_id=1, target_token_id=3)],
            start_layer_idx=3,
        )


def test_apply_dynamic_cache_token_transport_rejects_duplicate_targets() -> None:
    cache = FakeDynamicCache()

    with pytest.raises(ValueError, match="duplicate target"):
        apply_dynamic_cache_token_transport(
            cache,
            [
                CacheTokenMove(source_token_id=1, target_token_id=3),
                CacheTokenMove(source_token_id=2, target_token_id=3),
            ],
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_transport_cycles_and_repeated_sources_preserve_snapshot(dtype, noncontiguous) -> None:
    cache = FakeDynamicCache()
    base = torch.arange(2 * 3 * 7 * 4, dtype=torch.float32).view(2, 3, 7, 4).to(dtype)
    if noncontiguous:
        base = base.transpose(0, 1)
    cache.key_cache = [base.clone(), (base + 10).clone()]
    cache.value_cache = [(base + 100).clone(), (base + 200).clone()]
    before = [tensor.clone() for tensor in cache.key_cache + cache.value_cache]
    moves = [CacheTokenMove(1, 2), CacheTokenMove(2, 1), CacheTokenMove(1, 4)]

    summary = apply_dynamic_cache_token_transport(cache, moves)

    assert summary.applied_move_count == 3
    assert summary.layer_count == 2
    for original, actual in zip(before, cache.key_cache + cache.value_cache, strict=True):
        expected = original.clone()
        for move in moves:
            expected[:, :, move.target_token_id, :] = original[:, :, move.source_token_id, :]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
