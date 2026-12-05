"""Joint observers on pinned CPU cache/sensor code with a synthetic model/renderer."""

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_cache_slot_trace import Decoder, invoke
from test_sensor_origin_trace import env_factory as env_factory

from baselines.vla_cache.run_libero_subset_eval import (
    _install_frame_coherence_trace,
    _install_sensor_origin_trace,
)
from georeuse.experiments import frame_coherence_capture as capture_module
from georeuse.experiments import libero_correspondence as correspondence
from georeuse.experiments.cache_slot_trace import CACHE_SHA, CacheSlotObserver, CacheSlotTrace
from georeuse.experiments.temporal_frame_protocol import image_fingerprint
from georeuse.experiments.vision_boundary_capture import install_vision_boundary_capture
from georeuse.experiments.vla_cache_rollout_geometry import SameFrameGeometryTracer

torch = pytest.importorskip("torch")
DynamicCache = pytest.importorskip("transformers.cache_utils").DynamicCache
pytestmark = pytest.mark.skipif(
    hashlib.sha256(Path(inspect.getfile(DynamicCache)).read_bytes()).hexdigest() != CACHE_SHA,
    reason="requires captured patched CPU cache implementation",
)


class Vision(torch.nn.Module):
    def forward(self, pixels):
        return pixels.mean(dim=(2, 3))[:, :1].unsqueeze(2).expand(1, 8, 3)


def run_queries(env, directory, monkeypatch, *, enabled, fail=False, mutate=False):
    directory.mkdir()
    original_render = env.sim.render

    def render(*args, **kwargs):
        rgb, depth = original_render(*args, **kwargs)
        return rgb, np.full_like(depth, 0.5)

    env.sim.render = render
    calibration = {
        camera: {"intrinsics": np.eye(3), "world_from_camera": np.eye(4)}
        for camera in capture_module.CAMERAS.values()
    }
    monkeypatch.setattr(correspondence, "extract_camera_calibration", lambda *a, **k: calibration)
    monkeypatch.setattr(capture_module, "pin_frame_sources", lambda upstream: {})
    monkeypatch.setattr(capture_module, "passive_geometry_runtime_facts", lambda env: {})
    tracer = SameFrameGeometryTracer(trace_path=directory / "geometry.jsonl")
    tracer.set_env(env, camera_height=2, camera_width=2)
    vision, projector = Vision().eval(), torch.nn.Identity().eval()
    layers = [Decoder(0), Decoder(1)]
    results, counters = [], []
    events = []

    def prepare(raw, size):
        events.append("prepare")
        return {
            "full_image": raw["agentview_image"].copy(),
            "wrist_image": raw["robot0_eye_in_hand_image"].copy(),
        }, None

    def action(cfg, model, observation, task, last_caches=None):
        query = len(results)
        tracer._query_index += 1
        events.append("geometry")
        frames = tracer._capture_current_frames()
        assert all(frame.depth_m.shape == (2, 2) for frame in frames.values())
        images = np.concatenate(
            [observation[name].transpose(2, 0, 1) for name in ("full_image", "wrist_image")], axis=0
        )
        pixels = torch.tensor(np.concatenate([images, images], axis=0), dtype=torch.float32)[None]
        events.append("vision")
        features = projector(vision(pixels))
        cache = DynamicCache.from_legacy_cache(
            last_caches["past_key_values"].to_legacy_cache() if last_caches else None,
        )
        for layer in layers:
            invoke(layer, cache, query, list(range(10)))
        random_value = np.random.random() + float(torch.rand(()))
        actions = np.full((8, 7), random_value + float(features.sum()))
        result = (actions, {"past_key_values": cache}, [], {})
        results.append(result)
        counters.append((env.sim.render_calls, env.sim.forward_calls, env.sim.tick))
        if fail and query == 1:
            raise RuntimeError("partial model query")
        if mutate and query == 1:
            observation["full_image"][:] = 77
        return result

    upstream = SimpleNamespace(
        prepare_observation=prepare, get_action=action, get_libero_env=lambda: (env, "task")
    )
    originals = upstream.prepare_observation, upstream.get_action, upstream.get_libero_env
    slot = None
    if enabled:
        observer = CacheSlotObserver(DynamicCache, layers)
        slot = CacheSlotTrace(observer, directory / "slots.jsonl", patches_per_camera=4)
        observer.install()
        slot.boundary_capture = install_vision_boundary_capture(
            vision,
            projector,
            path=directory / "vision.jsonl",
            patches_per_camera=4,
        )
        slot.install_action(upstream)
    sensor = _install_sensor_origin_trace(
        upstream, directory / "origins.jsonl" if enabled else None
    )
    coherence = _install_frame_coherence_trace(
        upstream,
        tracer,
        directory / "frames.jsonl" if enabled else None,
        sensor_origin_reader=sensor.origins if sensor else None,
        metric_depth_observer=sensor.record_metric_depth if sensor else None,
    )
    np.random.seed(19)
    torch.manual_seed(19)
    try:
        upstream.get_libero_env()
        env.env.reset()
        cache = None
        for query in range(3):
            if query == 2:
                env.env.reset()
                cache = None
                tracer._query_index = -1
            raw = env.env._get_observations(force_update=True)
            env.sim.step()
            observation = upstream.prepare_observation(raw, 2)[0]
            if fail and query == 1:
                with pytest.raises(RuntimeError, match="partial model query"):
                    upstream.get_action(None, None, observation, "task", last_caches=cache)
                assert not slot.observer.active
                assert all(
                    not state.known for layer in slot.observer.ledger.layers for state in layer
                )
            else:
                returned = upstream.get_action(None, None, observation, "task", last_caches=cache)
                assert returned is results[-1]
                cache = returned[1]
    finally:
        tracer.geometry_capture_observer = None
        tracer.metric_depth_observer = None
        if coherence:
            coherence.close()
        if slot:
            slot.close()
        if sensor:
            sensor.close()
    assert (upstream.prepare_observation, upstream.get_action, upstream.get_libero_env) == originals
    assert not vision._forward_hooks and not projector._forward_hooks
    assert all("update" not in vars(value) for value in env.env._observables.values())
    return results, counters, events, np.random.get_state(), torch.get_rng_state()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()][1:]


def test_joint_trace_preserves_outputs_cache_sampling_and_rng(env_factory, tmp_path, monkeypatch):
    baseline = run_queries(env_factory(), tmp_path / "off", monkeypatch, enabled=False)
    traced = run_queries(env_factory(), tmp_path / "on", monkeypatch, enabled=True)
    assert baseline[1:3] == traced[1:3]
    np.testing.assert_array_equal(baseline[3][1], traced[3][1])
    assert baseline[3][2:] == traced[3][2:] and torch.equal(baseline[4], traced[4])
    for original, observed in zip(baseline[0], traced[0], strict=True):
        np.testing.assert_array_equal(original[0], observed[0])
        for name in ("key_cache", "value_cache"):
            for a, b in zip(
                getattr(original[1]["past_key_values"], name),
                getattr(observed[1]["past_key_values"], name),
                strict=True,
            ):
                assert torch.equal(a, b)
    frame_rows, slot_rows, boundaries = (
        rows(tmp_path / "on" / name) for name in ("frames.jsonl", "slots.jsonl", "vision.jsonl")
    )
    assert [(row["episode"], row["query"]) for row in frame_rows] == [(0, 0), (0, 1), (1, 0)]
    for frame, slot, boundary in zip(frame_rows, slot_rows, boundaries, strict=True):
        assert frame["succeeded"] and frame["source_association_known"]
        assert (frame["episode"], frame["query"]) == (slot["episode"], slot["query"])
        assert (slot["episode"], slot["query"]) == (boundary["episode"], boundary["query"])
        assert boundary["evidence"]["current_images"] == slot["current_images"]
        assert frame["actions"] == slot["actions"]
        for stream in capture_module.CAMERAS:
            origin = frame["geometry_sensor_origins"][stream]["origins"]
            assert origin["rgb"]["known"] and origin["depth"]["known"]
            assert origin["rgb"]["sample_sequence"] == origin["depth"]["sample_sequence"]
            assert "conversion_lineage" in origin["depth"]
        with np.load(tmp_path / "on" / frame["array_file"], allow_pickle=False) as arrays:
            expected = [
                image_fingerprint(arrays[f"query_{stream}_rgb"])
                for stream in capture_module.CAMERAS
            ]
        assert expected == boundary["evidence"]["current_images"]


@pytest.mark.parametrize("condition", ["fail", "mutate"])
def test_joint_failure_or_mutation_retains_unknown_then_reset_recovers(
    env_factory,
    tmp_path,
    monkeypatch,
    condition,
):
    run_queries(env_factory(), tmp_path / "trace", monkeypatch, enabled=True, **{condition: True})
    frame_rows = rows(tmp_path / "trace/frames.jsonl")
    slot_rows = rows(tmp_path / "trace/slots.jsonl")
    assert not frame_rows[1]["source_association_known"]
    assert frame_rows[2]["source_association_known"] and frame_rows[2]["episode"] == 1
    if condition == "fail":
        assert not slot_rows[1]["succeeded"]
    else:
        assert not slot_rows[1]["input_images_unchanged"]
