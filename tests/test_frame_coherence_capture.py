import json
from types import SimpleNamespace

import numpy as np
import pytest

from georeuse.experiments.frame_coherence_capture import (
    CAMERAS,
    FrameCoherenceCapture,
    install_frame_coherence_capture,
)


def raw(value):
    return {
        f"{camera}_{suffix}": np.full(shape, value + index, dtype=dtype)
        for index, camera in enumerate(CAMERAS.values())
        for suffix, shape, dtype in (("image", (4, 4, 3), np.uint8),
                                     ("depth", (4, 4, 1), np.float32))
    }


def prepare(observation, resize_size):
    images = [observation[f"{camera}_image"][::-1, ::-1].copy() for camera in CAMERAS.values()]
    return {"full_image": images[0], "wrist_image": images[1]}, images[0]


def geometry(observation):
    return {camera: (None, {"intrinsics": np.eye(3), "world_from_camera": np.eye(4)},
                     SimpleNamespace(rgb=observation[f"{camera}_image"],
                                     depth_m=observation[f"{camera}_depth"][..., 0]))
            for camera in CAMERAS.values()}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()][1:]


def test_disabled_is_noop():
    assert install_frame_coherence_capture(object()) is None


def test_query_preserves_outputs_and_private_raw_arrays_across_refresh(tmp_path):
    path = tmp_path / "frames.jsonl"
    capture = FrameCoherenceCapture(path)
    observation = raw(4)
    seen = []

    def action(*args, **kwargs):
        observation["agentview_image"][:] = 99
        capture.record_geometry(geometry(observation), runtime_facts={"convention": "opengl"},
                                geometry_query=0)
        observation["agentview_image"][:] = 77
        result = (np.zeros((8, 7)), object(), [], {})
        seen.append(result)
        return result

    upstream = SimpleNamespace(prepare_observation=prepare, get_action=action)
    capture.install(upstream)
    prepared = upstream.prepare_observation(observation, 4)
    try:
        result = upstream.get_action(None, None, prepared[0], "task", last_caches=None)
        assert result is seen[0]
        assert np.all(prepared[0]["full_image"] == 4)
    finally:
        capture.close()
    assert upstream.prepare_observation is prepare and upstream.get_action is action
    record = rows(path)[0]
    assert record["source_association_known"] and record["input_images_unchanged"]
    assert not record["physical_registration_validated"]
    assert record["raw_geometry_rgb_equal"] == {"primary": False, "wrist": True}
    with np.load(path.parent / record["array_file"], allow_pickle=False) as arrays:
        assert np.all(arrays["model_raw_primary_rgb"] == 4)
        assert np.all(arrays["geometry_primary_rgb"] == 99)


@pytest.mark.parametrize("scenario", ["missing", "copied", "mutated", "stale"])
def test_unproven_preparation_fails_closed_without_changing_action(tmp_path, scenario):
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")
    preparation = capture.wrap_prepare(prepare)
    prepared = preparation(raw(1), 4)[0]
    if scenario == "missing":
        capture.pending = None
    elif scenario == "copied":
        prepared = {key: value.copy() for key, value in prepared.items()}
    elif scenario == "mutated":
        prepared["full_image"][:] = 55
    else:
        preparation(raw(3), 4)
    result = (np.zeros((8, 7)), {}, [], {})
    try:
        assert capture.wrap_action(lambda *args, **kwargs: result)(
            None, None, prepared, "task", last_caches=None,
        ) is result
    finally:
        capture.close()
    assert not rows(capture.path)[0]["prepared_source_bound"]


def test_epoch_reset_repeated_query_and_foreign_cache_are_unknown(tmp_path):
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")
    preparation = capture.wrap_prepare(prepare)

    def action(*args, **kwargs):
        capture.record_geometry(geometry(raw(4)), runtime_facts={}, geometry_query=9)
        return np.zeros((8, 7)), {}, [], {}

    wrapped = capture.wrap_action(action)
    try:
        first = wrapped(None, None, preparation(raw(4), 4)[0], "task", last_caches=None)
        # Same image object without a new preparation is deliberately not rebound.
        wrapped(None, None, {"full_image": np.zeros((4, 4, 3), dtype=np.uint8),
                             "wrist_image": np.zeros((4, 4, 3), dtype=np.uint8)},
                "task", last_caches=first[1])
        wrapped(None, None, preparation(raw(4), 4)[0], "task", last_caches={"foreign": True})
        wrapped(None, None, preparation(raw(4), 4)[0], "task", last_caches=None)
    finally:
        capture.close()
    records = rows(capture.path)
    assert [(row["episode"], row["query"]) for row in records] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    assert records[0]["source_association_known"] and records[-1]["source_association_known"]
    assert not records[1]["prepared_source_bound"] and not records[2]["cache_envelope_known"]


def test_failed_query_keeps_partial_evidence_and_exception(tmp_path):
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")

    def action(*args, **kwargs):
        capture.record_geometry(geometry(raw(2)), runtime_facts={}, geometry_query=0)
        raise RuntimeError("model failed")

    prepared = capture.wrap_prepare(prepare)(raw(1), 4)[0]
    try:
        with pytest.raises(RuntimeError, match="model failed"):
            capture.wrap_action(action)(None, None, prepared, "task", last_caches=None)
        assert capture.active is None and capture.pending is None
    finally:
        capture.close()
    record = rows(capture.path)[0]
    assert not record["succeeded"] and not record["source_association_known"]
    assert "model failed" in record["error"]
    assert (tmp_path / record["array_file"]).exists()


def test_input_mutation_is_recorded_and_output_identity_preserved(tmp_path):
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")
    prepared = capture.wrap_prepare(prepare)(raw(1), 4)[0]
    expected = (np.zeros((8, 7)), {}, [], {})

    def action(*args, **kwargs):
        args[2]["full_image"][:] = 66
        capture.record_geometry(geometry(raw(1)), runtime_facts={}, geometry_query=0)
        return expected

    try:
        result = capture.wrap_action(action)(None, None, prepared, "task", last_caches=None)
        assert result is expected
    finally:
        capture.close()
    record = rows(capture.path)[0]
    assert not record["input_images_unchanged"] and not record["source_association_known"]


def test_install_preflight_and_ownership_do_not_clobber_another_hook(tmp_path):
    upstream = SimpleNamespace(prepare_observation=prepare, get_action=None)
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")
    with pytest.raises(ValueError, match="callable"):
        capture.install(upstream)
    assert upstream.prepare_observation is prepare
    upstream.get_action = lambda *args, **kwargs: None
    capture.install(upstream)
    owned = upstream.get_action
    upstream.get_action = object()
    with pytest.raises(ValueError, match="ownership"):
        capture.close()
    upstream.get_action = owned
    capture.close()
    capture.close()


def test_duplicate_geometry_query_rejected_and_inactive_callback_noop(tmp_path):
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")
    capture.record_geometry(object(), runtime_facts=object(), geometry_query=-1)

    def action(*args, **kwargs):
        capture.record_geometry(geometry(raw(1)), runtime_facts={}, geometry_query=0)
        capture.record_geometry(geometry(raw(1)), runtime_facts={}, geometry_query=0)

    prepared = capture.wrap_prepare(prepare)(raw(1), 4)[0]
    try:
        with pytest.raises(ValueError, match="one geometry"):
            capture.wrap_action(action)(None, None, prepared, "task", last_caches=None)
    finally:
        capture.close()


def test_shallow_temporal_forwarding_is_bound_but_missing_depth_is_unknown(tmp_path):
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")
    prepared = capture.wrap_prepare(prepare)(raw(2), 4)[0]
    forwarded = dict(prepared, prev_images=[image.copy() for image in prepared.values()])

    def action(*args, **kwargs):
        captured = geometry(raw(2))
        captured["agentview"][2].depth_m = None
        capture.record_geometry(captured, runtime_facts={}, geometry_query=0)
        return np.zeros((8, 7)), {}, [], {}

    try:
        capture.wrap_action(action)(None, None, forwarded, "task", last_caches=None)
    finally:
        capture.close()
    record = rows(capture.path)[0]
    assert record["prepared_source_bound"] and record["raw_source_complete"]
    assert not record["geometry_complete"] and not record["source_association_known"]


def test_missing_raw_camera_and_failed_preparation_cannot_reuse_stale_sources(tmp_path):
    capture = FrameCoherenceCapture(tmp_path / "frames.jsonl")

    def no_raw(observation, resize_size):
        return prepare(raw(4), resize_size)

    prepared = capture.wrap_prepare(no_raw)({}, 4)[0]

    def action(*args, **kwargs):
        capture.record_geometry(geometry(raw(4)), runtime_facts={}, geometry_query=0)
        return np.zeros((8, 7)), {}, [], {}

    try:
        capture.wrap_action(action)(None, None, prepared, "task", last_caches=None)
        capture.wrap_prepare(prepare)(raw(2), 4)

        def failure(*args, **kwargs):
            raise RuntimeError("preparation failed")

        with pytest.raises(RuntimeError, match="preparation failed"):
            capture.wrap_prepare(failure)(raw(3), 4)
        assert capture.pending is None
    finally:
        capture.close()
    record = rows(capture.path)[0]
    assert record["prepared_source_bound"] and not record["raw_source_complete"]
    assert not record["source_association_known"]
