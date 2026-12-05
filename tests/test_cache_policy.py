import numpy as np
import pytest

from georeuse.cache import NeuralStateCache
from georeuse.policy import (
    ExactAddressReusePolicy,
    GeometryAddressReusePolicy,
    ImageTokenReusePolicy,
    NoReusePolicy,
)
from georeuse.types import CacheAddress, CacheEntry, CoherenceStatus


def make_entry(
    *,
    layer: int = 0,
    voxel: tuple[int, int, int] = (0, 0, 1),
    token_index: int | None = 0,
    coherence: CoherenceStatus = CoherenceStatus.VALID,
    step: int = 0,
) -> CacheEntry:
    return CacheEntry(
        address=CacheAddress(layer=layer, voxel=voxel, token_index=token_index),
        state=np.ones((2, 3), dtype=np.float64),
        world_centroid_m=np.array(voxel, dtype=np.float64),
        created_step=step,
        coherence=coherence,
    )


def test_cache_insert_lookup_and_invalidate_preserves_entry() -> None:
    cache = NeuralStateCache()
    entry = make_entry()

    cache.insert(entry)
    assert cache.lookup_valid(entry.address) == entry

    invalidated = cache.invalidate(entry.address, status=CoherenceStatus.MOVED)

    assert invalidated is not None
    assert invalidated.coherence is CoherenceStatus.MOVED
    assert cache.get(entry.address) == invalidated
    assert cache.lookup_valid(entry.address) is None


def test_cache_capacity_evicts_least_recently_used_entry() -> None:
    cache = NeuralStateCache(capacity=2)
    first = make_entry(token_index=0, voxel=(0, 0, 0), step=0)
    second = make_entry(token_index=1, voxel=(1, 0, 0), step=1)
    third = make_entry(token_index=2, voxel=(2, 0, 0), step=2)

    cache.insert(first)
    cache.insert(second)
    assert cache.get(first.address) is first
    cache.insert(third)

    assert second.address not in cache
    assert first.address in cache
    assert third.address in cache


def test_cache_rejects_valid_status_for_invalidation() -> None:
    cache = NeuralStateCache()
    entry = make_entry()
    cache.insert(entry)

    with pytest.raises(ValueError, match="must not be VALID"):
        cache.invalidate(entry.address, status=CoherenceStatus.VALID)


def test_no_reuse_policy_always_recomputes() -> None:
    cache = NeuralStateCache()
    address = CacheAddress(layer=0, voxel=(0, 0, 0), token_index=0)

    decision = NoReusePolicy().decide(cache, address)

    assert decision.reuse is False
    assert decision.score == 0.0


def test_exact_address_policy_requires_valid_exact_key() -> None:
    cache = NeuralStateCache()
    entry = make_entry(coherence=CoherenceStatus.VALID)
    cache.insert(entry)

    hit = ExactAddressReusePolicy().decide(cache, entry.address)
    miss = ExactAddressReusePolicy().decide(cache, CacheAddress(layer=0, voxel=(9, 9, 9)))

    assert hit.reuse is True
    assert miss.reuse is False


def test_image_token_policy_reuses_same_token_even_when_voxel_changes() -> None:
    cache = NeuralStateCache()
    cached = make_entry(layer=2, voxel=(0, 0, 1), token_index=5)
    cache.insert(cached)
    changed_physical_region = CacheAddress(layer=2, voxel=(9, 9, 9), token_index=5)

    decision = ImageTokenReusePolicy().decide(cache, changed_physical_region)

    assert decision.reuse is True
    assert decision.address == cached.address
    assert decision.address.voxel != changed_physical_region.voxel


def test_geometry_policy_reuses_same_voxel_after_token_moves() -> None:
    cache = NeuralStateCache()
    cached = make_entry(layer=2, voxel=(4, -1, 7), token_index=5)
    cache.insert(cached)
    moved_token_address = CacheAddress(layer=2, voxel=(4, -1, 7), token_index=11)

    geometry_decision = GeometryAddressReusePolicy().decide(cache, moved_token_address)
    image_decision = ImageTokenReusePolicy().decide(cache, moved_token_address)

    assert geometry_decision.reuse is True
    assert geometry_decision.address == cached.address
    assert image_decision.reuse is False


def test_policies_reject_stale_entries() -> None:
    cache = NeuralStateCache()
    stale = make_entry(coherence=CoherenceStatus.STALE)
    cache.insert(stale)

    exact = ExactAddressReusePolicy().decide(cache, stale.address)
    image = ImageTokenReusePolicy().decide(cache, stale.address)
    geometry = GeometryAddressReusePolicy().decide(cache, stale.address)

    assert exact.reuse is False
    assert image.reuse is False
    assert geometry.reuse is False
