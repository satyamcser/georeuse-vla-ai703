import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from georeuse.experiments.cache_slot_trace import (
    CACHE_SHA,
    CacheSlotObserver,
    CacheSlotTrace,
    install_cache_slot_trace,
    validate_bos_insertion,
)

torch = pytest.importorskip("torch")
DynamicCache = pytest.importorskip("transformers.cache_utils").DynamicCache
pytestmark = pytest.mark.skipif(
    hashlib.sha256(Path(inspect.getfile(DynamicCache)).read_bytes()).hexdigest() != CACHE_SHA,
    reason="requires captured patched cache implementation",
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


def obs(value):
    return {"full_image": np.full((4, 4, 3), value, dtype=np.uint8),
            "wrist_image": np.full((4, 4, 3), value + 100, dtype=np.uint8)}


def controller(tmp_path):
    layers = [Decoder(0), Decoder(1)]
    observer = CacheSlotObserver(DynamicCache, layers)
    trace = CacheSlotTrace(observer, tmp_path / "slots.jsonl", patches_per_camera=4)
    observer.install()
    seen = []

    def action(cfg, model, observation, task, last_caches=None):
        cache = DynamicCache.from_legacy_cache(
            last_caches["past_key_values"].to_legacy_cache() if last_caches else None,
        )
        query = len(seen)
        invoke(layers[0], cache, query, list(range(10)))
        invoke(layers[1], cache, query,
               list(range(10)) if last_caches is None else [0, 2, 4, 6, 8, 9])
        result = ([[query] * 7] * 8, {"past_key_values": cache}, [], {})
        seen.append((observation, result))
        return result

    return trace, action, seen


def test_trace_off_does_not_inspect_or_change_anything():
    upstream = SimpleNamespace(get_action=object())
    original = upstream.get_action
    assert install_cache_slot_trace(upstream, object()) is None
    assert upstream.get_action is original


def test_boundary_without_slot_trace_rejected_before_model(tmp_path):
    with pytest.raises(ValueError, match="explicit slot trace"):
        install_cache_slot_trace(object(), object(), boundary_trace_path=tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_boundaries_share_query_epoch_preserve_action_and_cache_outputs(tmp_path):
    from georeuse.experiments.vision_boundary_capture import install_vision_boundary_capture

    class Vision(torch.nn.Module):
        def forward(self, pixels):
            return pixels.mean(dim=(2, 3))[:, :1].unsqueeze(2).expand(1, 8, 3)

    vision, projector = Vision().eval(), torch.nn.Identity().eval()
    trace, action, seen = controller(tmp_path)
    path = tmp_path / "boundaries.jsonl"
    trace.boundary_capture = install_vision_boundary_capture(
        vision, projector, path=path, patches_per_camera=4,
    )

    def boundary_action(*args, **kwargs):
        projector(vision(torch.ones(1, 12, 2, 2)))
        return action(*args, **kwargs)

    try:
        wrapped = trace.wrap_action(boundary_action)
        result = wrapped(None, None, obs(0), "task", last_caches=None)
        assert result is seen[-1][1]
        returned_cache = result[1]["past_key_values"]
        result2 = wrapped(None, None, obs(8), "task", last_caches=result[1])
        assert result2 is seen[-1][1]
        expected = torch.arange(10, dtype=torch.float32).reshape(1, 1, 10, 1) + 1000
        assert torch.equal(expected, returned_cache.key_cache[0])
    finally:
        trace.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()][1:]
    assert [(row["episode"], row["query"]) for row in rows] == [(0, 0), (0, 1)]
    assert all(row["succeeded"] for row in rows)
    assert not vision._forward_hooks and not projector._forward_hooks


def test_unobserved_georeuse_copies_and_uncorrected_protocol_rejected_before_model(tmp_path):
    for kwargs in ({}, {"protocol": "cache-epoch", "use_vla_cache": True, "cache_mode": "x"}):
        with pytest.raises(ValueError, match="official"):
            install_cache_slot_trace(object(), object(), trace_path=tmp_path / "unused", **kwargs)
    assert not (tmp_path / "unused").exists()


def test_query_trace_output_identity_two_cameras_grid_epochs_and_restore(tmp_path):
    trace, action, seen = controller(tmp_path)
    upstream = SimpleNamespace(get_action=action)
    trace.install_action(upstream)
    original_obs = obs(0)
    try:
        result = upstream.get_action(None, None, original_obs, "task", last_caches=None)
        assert result is seen[-1][1] and original_obs is seen[-1][0]
        original_obs["full_image"][:] = 44
        result2 = upstream.get_action(None, None, obs(8), "task", last_caches=result[1])
        assert result2 is seen[-1][1]
        assert trace.observer.ledger.layers[1][1].frame.query == 0
        assert trace.observer.ledger.layers[1][6].frame.query == 1
        assert trace.patch_address(1) == {
            "camera": "primary", "vla_patch_id": 0, "geometry_patch_id": 3,
        }
        assert trace.patch_address(8) == {
            "camera": "wrist", "vla_patch_id": 3, "geometry_patch_id": 0,
        }
        assert trace.patch_address(0) is None and trace.patch_address(9) is None
    finally:
        trace.close()
    assert upstream.get_action is action
    rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
    assert rows[0]["scope"].startswith("instrumented")
    assert [row["query"] for row in rows[1:]] == [0, 1]
    assert rows[2]["envelope_association_known"] and rows[2]["input_images_unchanged"]
    assert rows[1]["current_images"][0]["sha256"] != rows[2]["current_images"][0]["sha256"]


def test_reset_new_episode_clears_metadata(tmp_path):
    trace, action, _ = controller(tmp_path)
    wrapped = trace.wrap_action(action)
    try:
        result = wrapped(None, None, obs(0), "task", last_caches=None)
        wrapped(None, None, obs(8), "task", last_caches=result[1])
        wrapped(None, None, obs(20), "new task", last_caches=None)
        assert trace.episode == 1 and trace.query == 1
        assert trace.observer.ledger.layers[1][1].frame.episode == 1
    finally:
        trace.close()


def test_failed_query_invalidates_tensors_without_swallowing_exception(tmp_path):
    trace, action, _ = controller(tmp_path)
    try:
        result = trace.wrap_action(action)(None, None, obs(0), "task", last_caches=None)

        def failure(*args, **kwargs):
            action(*args, **kwargs)
            raise RuntimeError("partially written")

        with pytest.raises(RuntimeError, match="partially written"):
            trace.wrap_action(failure)(None, None, obs(8), "task", last_caches=result[1])
        assert all(not state.known for layer in trace.observer.ledger.layers for state in layer)
        assert not trace.observer.active
    finally:
        trace.close()
    rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
    assert not rows[-1]["succeeded"]


def test_original_rgb_mutation_does_not_gain_false_frame_provenance(tmp_path):
    trace, action, _ = controller(tmp_path)

    def mutation(*args, **kwargs):
        result = action(*args, **kwargs)
        args[2]["full_image"][:] = 77
        return result

    try:
        trace.wrap_action(mutation)(None, None, obs(0), "task", last_caches=None)
        assert all(not state.known for layer in trace.observer.ledger.layers for state in layer)
    finally:
        trace.close()


def test_bos_insertion_contract_uses_parsed_actual_method_not_model_name():
    class Correct:
        def method(self, input_embeddings, projected_patch_embeddings):
            multimodal_embeddings = torch.cat(
                [input_embeddings[:, :1, :], projected_patch_embeddings,
                 input_embeddings[:, 1:, :]], dim=1,
            )
            return multimodal_embeddings

    class Wrong:
        def method(self, input_embeddings, projected_patch_embeddings):
            multimodal_embeddings = torch.cat(
                [projected_patch_embeddings, input_embeddings], dim=1,
            )
            return multimodal_embeddings

    validate_bos_insertion(Correct.method)
    with pytest.raises(ValueError, match="BOS insertion"):
        validate_bos_insertion(Wrong.method)
