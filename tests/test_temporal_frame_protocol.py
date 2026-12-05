import json
from types import SimpleNamespace

import numpy as np
import pytest

from georeuse.experiments.temporal_frame_protocol import (
    TemporalFrameProtocol,
    image_fingerprint,
    install_temporal_frame_protocol,
)


def observation(value):
    current = np.full((4, 4, 3), value, dtype=np.uint8)
    wrist = current + 100
    return {"full_image": current, "wrist_image": wrist, "prev_images": [current, wrist]}


def result(cache):
    return [np.zeros(7)] * 8, cache, [], {"time_elapsed": 0.0}


def test_faithful_trace_off_installs_nothing():
    upstream = SimpleNamespace(get_action=object(), initialize_model=object())
    before = vars(upstream).copy()
    assert install_temporal_frame_protocol(
        upstream, object(), protocol="faithful-upstream"
    ) is None
    assert vars(upstream) == before


@pytest.mark.parametrize("protocol", ["faithful-upstream", "cache-epoch"])
def test_query_epoch_two_cameras_and_private_storage(tmp_path, protocol):
    trace = tmp_path / "trace.jsonl"
    control = TemporalFrameProtocol(protocol, trace)
    seen = []
    prepare = control.wrap_prepare(lambda images: [np.asarray(image) for image in images])
    static = control.wrap_static(lambda current, previous, top_k: [1, 2])

    def action(cfg, model, obs, task_description, last_caches=None):
        current = prepare([obs["full_image"], obs["wrist_image"]])
        previous = prepare(obs["prev_images"])
        seen.append([int(image[0, 0, 0]) for image in previous])
        if last_caches is not None:
            for cur, prev in zip(current, previous, strict=True):
                static(cur, prev, top_k=150)
        return result({"epoch": len(seen)})

    wrapped = control.wrap_action(action)
    original = observation(0)
    cache = wrapped(None, None, original, "test", last_caches=None)[1]
    original["full_image"][:] = 44
    original["wrist_image"][:] = 144
    second = observation(8)
    next_cache = wrapped(None, None, second, "test", last_caches=cache)[1]
    wrapped(None, None, observation(16), "test", last_caches=next_cache)
    assert seen == ([[0, 100], [0, 100], [8, 108]] if protocol == "cache-epoch"
                    else [[0, 100], [8, 108], [16, 116]])
    assert second["prev_images"][0][0, 0, 0] == 8
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [row["query_index"] for row in rows] == [0, 1, 2]
    assert rows[1]["cache_epoch_images"][0] == image_fingerprint(observation(0)["full_image"])
    assert len(rows[1]["static_calls"]) == 2
    assert rows[1]["prepared_calls"][1] == (
        rows[1]["cache_epoch_prepared_images"] if protocol == "cache-epoch"
        else rows[1]["prepared_calls"][0]
    )


def test_episode_cache_reset_and_unknown_cache(tmp_path):
    control = TemporalFrameProtocol("cache-epoch", tmp_path / "trace.jsonl")
    seen = []

    def action(cfg, model, obs, task_description, last_caches=None):
        seen.append(int(obs["prev_images"][0][0, 0, 0]))
        return result({})

    wrapped = control.wrap_action(action)
    first = wrapped(None, None, observation(0), "test", last_caches=None)[1]
    wrapped(None, None, observation(8), "test", last_caches=first)
    wrapped(None, None, observation(20), "new episode", last_caches=None)
    assert seen == [0, 0, 20]
    assert control.episode_index == 1
    assert control.query_index == 1
    with pytest.raises(ValueError, match="unknown"):
        wrapped(None, None, observation(24), "test", last_caches={})


def test_failed_query_does_not_commit_image_history(tmp_path):
    control = TemporalFrameProtocol("cache-epoch", tmp_path / "trace.jsonl")
    success = control.wrap_action(lambda *args, **kwargs: result({}))
    cache = success(None, None, observation(0), "test", last_caches=None)[1]

    def failure(*args, **kwargs):
        raise RuntimeError("test failure")

    with pytest.raises(RuntimeError, match="test failure"):
        control.wrap_action(failure)(None, None, observation(8), "test", last_caches=cache)
    assert control.cache is cache
    assert int(control.images[0][0, 0, 0]) == 0
    assert control.query_index == 1
    assert control.active is None
    rows = [json.loads(line) for line in control.trace_path.read_text().splitlines()]
    assert rows[-1]["succeeded"] is False


def test_trace_exclusive_and_protocol_validation(tmp_path):
    path = tmp_path / "trace.jsonl"
    TemporalFrameProtocol(trace_path=path)
    with pytest.raises(FileExistsError):
        TemporalFrameProtocol(trace_path=path)
    with pytest.raises(ValueError, match="protocol"):
        TemporalFrameProtocol("ambiguous")


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_pixel_tensor_hash_includes_actual_input_bytes(tmp_path, dtype_name):
    import torch

    control = TemporalFrameProtocol(trace_path=tmp_path / "trace.jsonl")
    control.active = {}
    tensor = torch.arange(12, dtype=getattr(torch, dtype_name)).reshape(1, 3, 2, 2)
    prediction = control.wrap_predict(lambda **kwargs: kwargs["pixel_values"])
    assert prediction(pixel_values=tensor) is tensor
    fingerprint = control.active["model_pixel_tensor"]
    assert fingerprint["shape"] == [1, 3, 2, 2]
    assert fingerprint["dtype"] == str(tensor.dtype)
    tensor[0, 0, 0, 0] = 99
    prediction(pixel_values=tensor)
    assert fingerprint["sha256"] != control.active["model_pixel_tensor"]["sha256"]
