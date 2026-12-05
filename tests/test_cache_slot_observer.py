import hashlib
import inspect
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers_cache = pytest.importorskip("transformers.cache_utils")
DynamicCache = transformers_cache.DynamicCache

from georeuse.experiments.cache_slot_observer import CacheSlotObserver  # noqa: E402
from georeuse.experiments.cache_slot_provenance import FrameReference  # noqa: E402

pytestmark = pytest.mark.skipif(
    hashlib.sha256(Path(inspect.getfile(DynamicCache)).read_bytes()).hexdigest()
    != "c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422",
    reason="requires captured patched DynamicCache, not stock transformers",
)


class Decoder(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, key, *, past_key_value, cache_position, position_ids=None):
        return past_key_value.update(key, key + 100, self.layer, {"cache_position": cache_position})


def invoke(decoder, cache, query, positions):
    pos = torch.tensor(positions)
    keys = (1000 * query + pos).to(torch.float32).view(1, 1, -1, 1)
    return decoder(keys, past_key_value=cache, cache_position=pos, position_ids=pos.unsqueeze(0))


def initialize(observer, layers):
    observer.begin_query(0, 0, reset=True, frames={1: FrameReference(0, 0, "primary", "frame0")})
    cache = DynamicCache.from_legacy_cache()
    for layer in layers:
        invoke(layer, cache, 0, list(range(6)))
    observer.finish_query(succeeded=True)
    return cache


def test_hooks_preserve_actual_outputs_and_old_age_through_reconstruction_and_pruning():
    layers = [Decoder(0), Decoder(1)]
    with CacheSlotObserver(DynamicCache, layers).installed() as observer:
        cache = initialize(observer, layers)
        before = observer.ledger.snapshot()
        observer.begin_query(0, 1)
        cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
        result = invoke(layers[0], cache, 1, list(range(6)))
        invoke(layers[1], cache, 1, [0, 2, 4])
        observer.finish_query(succeeded=True)
        assert result[0] is cache.key_cache[0] and result[1] is cache.value_cache[0]
        assert [state.computation_query for state in observer.ledger.layers[1]] == [
            1, 0, 1, 0, 1, 0,
        ]
        assert observer.ledger.layers[1][1] == before[1][1]
        assert [event["kind"] for event in observer.events] == [
            "reconstruction", "decoder_write", "decoder_write",
        ]
        assert observer.events[0]["verified_alias"]
        assert observer.events[-1]["forwarded_positions"] == [0, 2, 4]


def test_append_records_destination_not_hint_and_no_visual_frame_assumption():
    layers = [Decoder(0), Decoder(1)]
    with CacheSlotObserver(DynamicCache, layers).installed() as observer:
        cache = initialize(observer, layers)
        before = observer.ledger.snapshot()
        observer.begin_query(0, 1, frames={1: FrameReference(0, 1, "primary", "frame1")})
        for layer in layers:
            invoke(layer, cache, 1, [1])
        assert observer.events[-1]["branch"] == "append"
        assert observer.events[-1]["destinations"] == [6]
        assert observer.events[-1]["forwarded_positions"] == [1]
        cache.crop(-1)
        observer.finish_query(succeeded=True)
        assert observer.ledger.snapshot() == before


def test_unknown_alias_reconstruction_never_refreshes_old_tensors():
    layers = [Decoder(0), Decoder(1)]
    with CacheSlotObserver(DynamicCache, layers).installed() as observer:
        cache = initialize(observer, layers)
        observer.begin_query(0, 1)
        cloned = tuple((key.clone(), value.clone()) for key, value in cache)
        cache = DynamicCache.from_legacy_cache(cloned)
        observer.finish_query(succeeded=True)
        assert not observer.events[0]["verified_alias"]
        assert all(not state.known for layer in observer.ledger.layers for state in layer)


def test_unscoped_update_is_unknown_not_fresh():
    layers = [Decoder(0), Decoder(1)]
    with CacheSlotObserver(DynamicCache, layers).installed() as observer:
        cache = initialize(observer, layers)
        observer.begin_query(0, 1)
        cache.update(torch.ones(1, 1, 2, 1), torch.ones(1, 1, 2, 1), 0,
                     {"cache_position": torch.tensor([0, 2])})
        observer.finish_query(succeeded=True)
        assert all(not state.known for layer in observer.ledger.layers for state in layer)


def test_failure_after_mutation_and_scope_cleanup_preserve_original_exception():
    class Failure(Decoder):
        fail = False

        def forward(self, key, *, past_key_value, cache_position, position_ids=None):
            result = super().forward(
                key, past_key_value=past_key_value, cache_position=cache_position,
            )
            if self.fail:
                raise RuntimeError("after real write")
            return result

    layers = [Failure(0)]
    observer = CacheSlotObserver(DynamicCache, layers)
    with observer.installed():
        cache = initialize(observer, layers)
        observer.begin_query(0, 1)
        layers[0].fail = True
        with pytest.raises(RuntimeError, match="after real write"):
            invoke(layers[0], cache, 1, [0, 2])
        observer.finish_query(succeeded=False)
        assert not observer._decoder_stack
        assert cache.key_cache[0][0, 0, 0, 0] == 1000
        assert all(not state.known for state in observer.ledger.layers[0])


def test_equal_valued_unassociated_cache_cannot_inherit_old_age():
    layers = [Decoder(0), Decoder(1)]
    with CacheSlotObserver(DynamicCache, layers).installed() as observer:
        cache = initialize(observer, layers)
        unrelated = DynamicCache.from_legacy_cache(
            tuple((key.clone(), value.clone()) for key, value in cache),
        )
        observer.begin_query(0, 1)
        invoke(layers[0], unrelated, 1, [0, 2])
        observer.finish_query(succeeded=True)
        assert observer.ledger.layers[0][0].known
        assert not observer.ledger.layers[0][1].known
        assert all(not state.known for state in observer.ledger.layers[1])
        assert cache.key_cache[0][0, 0, 0, 0] == 0


def test_hooks_noop_outside_query_and_restore_original_descriptors_and_instances():
    layers = [Decoder(0)]
    before = {name: DynamicCache.__dict__[name] for name in ("update", "crop", "from_legacy_cache")}
    observer = CacheSlotObserver(DynamicCache, layers)
    with observer.installed():
        cache = DynamicCache()
        invoke(layers[0], cache, 0, [0, 1])
        assert observer.ledger.snapshot() == () and observer.events == []
        with pytest.raises(ValueError, match="already installed"):
            CacheSlotObserver(DynamicCache, layers).install()
    assert all(DynamicCache.__dict__[name] is original for name, original in before.items())
    assert "forward" not in vars(layers[0])


def test_nested_queries_and_uninstall_during_query_rejected():
    observer = CacheSlotObserver(DynamicCache, [Decoder(0)])
    with observer.installed():
        observer.begin_query(0, 0, reset=True)
        with pytest.raises(ValueError, match="nested"):
            observer.begin_query(0, 1)
        with pytest.raises(ValueError, match="active"):
            observer.uninstall()
        observer.finish_query(succeeded=False)


def test_invalid_decoder_preflight_leaves_class_descriptors_unchanged():
    before = {name: DynamicCache.__dict__[name] for name in ("update", "crop", "from_legacy_cache")}
    with pytest.raises((AttributeError, TypeError)):
        CacheSlotObserver(DynamicCache, [object()]).install()
    assert all(DynamicCache.__dict__[name] is original for name, original in before.items())


def test_crop_on_unrelated_cache_does_not_preserve_lineage():
    layers = [Decoder(0)]
    with CacheSlotObserver(DynamicCache, layers).installed() as observer:
        cache = initialize(observer, layers)
        unrelated = DynamicCache.from_legacy_cache(
            tuple((key.clone(), value.clone()) for key, value in cache),
        )
        observer.begin_query(0, 1)
        unrelated.crop(4)
        observer.finish_query(succeeded=True)
        assert len(observer.ledger.layers[0]) == 4
        assert all(not state.known for state in observer.ledger.layers[0])


def test_unproven_reindex_marks_unknown_and_restores_inherited_method():
    layers = [Decoder(0)]
    existed = "reorder_cache" in vars(DynamicCache)
    original = DynamicCache.reorder_cache
    with CacheSlotObserver(DynamicCache, layers).installed() as observer:
        cache = initialize(observer, layers)
        before = cache.key_cache[0].clone()
        observer.begin_query(0, 1)
        cache.reorder_cache(torch.tensor([0]))
        observer.finish_query(succeeded=True)
        assert torch.equal(cache.key_cache[0], before)
        assert all(not state.known for state in observer.ledger.layers[0])
    assert ("reorder_cache" in vars(DynamicCache)) == existed
    assert DynamicCache.reorder_cache is original
