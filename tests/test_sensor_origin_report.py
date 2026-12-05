import copy

import pytest

from analysis.stage1_sensor_origin_report import paired_origin


def context(time):
    return {"environment": 0, "reset_epoch": 1, "lookup_state": {"time": time}}


def pair(time, sequence):
    state = {
        "time": time,
        "environment": 0,
        "reset_epoch": 1,
        "depth_conversion": {"extent": 1, "znear": 0.01, "zfar": 10},
        "camera_names": ["agentview"],
        "cam_xpos": [[0.0, 0.0, 0.0]],
        "cam_xmat": [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]],
        "image_convention": "opengl",
    }
    origin = {
        "known": True,
        "sample_sequence": sequence,
        "render_sensor": "agentview_image",
        "state_before": state,
        "state_after": copy.deepcopy(state),
    }
    return {"rgb": copy.deepcopy(origin), "depth": copy.deepcopy(origin)}


def test_witnessed_age_not_depth_read_time():
    result = paired_origin(pair(0.98, 1), pair(1.0, 2), context(1.0), context(1.0))
    assert result["raw_age_at_preparation_ms"] == pytest.approx(20.0)
    assert result["fresh_age_at_geometry_lookup_ms"] == 0
    assert result["camera_position_change_m"] == 0
    assert not result["physical_registration_validated"]


def test_different_rgb_depth_render_rejected():
    model = pair(0.98, 1)
    model["depth"]["sample_sequence"] = 3
    with pytest.raises(ValueError, match="same witnessed"):
        paired_origin(model, pair(1.0, 2), context(1.0), context(1.0))


def test_metric_depth_unknown_keeps_rgb_age_but_not_depth_lineage():
    fresh = pair(1.0, 2)
    fresh["depth"] = {"known": False, "reason": "unverified_observation_lineage"}
    result = paired_origin(pair(0.98, 1), fresh, context(1.0), context(1.0))
    assert result["known"] and result["raw_age_at_preparation_ms"] == pytest.approx(20.0)
    assert result["model_normalized_depth_lineage_known"]
    assert not result["fresh_metric_depth_lineage_known"]
    assert not result["physical_registration_validated"]


def test_unknown_and_non_atomic_preserved_as_unknown():
    model = pair(0.98, 1)
    model["rgb"]["known"] = False
    assert not paired_origin(model, pair(1.0, 2), context(1.0), context(1.0))["known"]
    model = pair(0.98, 1)
    for origin in model.values():
        origin["state_after"]["time"] = 0.99
    result = paired_origin(model, pair(1.0, 2), context(1.0), context(1.0))
    assert result == {"known": False, "reason": "state_changed_during_sensor_call"}


@pytest.mark.parametrize("time", [1.01, float("nan")])
def test_negative_or_nonfinite_age_rejected(time):
    with pytest.raises(ValueError):
        paired_origin(pair(time, 1), pair(1.0, 2), context(1.0), context(1.0))


def test_cross_epoch_origin_rejected():
    model = pair(0.98, 1)
    for origin in model.values():
        origin["state_before"]["reset_epoch"] = 0
        origin["state_after"]["reset_epoch"] = 0
    with pytest.raises(ValueError, match="another environment/reset"):
        paired_origin(model, pair(1.0, 2), context(1.0), context(1.0))
