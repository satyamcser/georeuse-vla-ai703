import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest

from analysis import stage1_registered_feature_report as feature
from georeuse.experiments.calibrated_model_registration import CalibratedModelRegistration
from georeuse.experiments.model_pixel_registration import CameraModelRegistration
from georeuse.types import CameraIntrinsics, SE3Transform


def bridge(rotate=True, crop=0.9, size=8, grid=2):
    return CalibratedModelRegistration(
        CameraModelRegistration(
            size,
            size,
            rotate,
            crop_area=crop,
            policy_width=size,
            policy_height=size,
            model_width=size,
            model_height=size,
            patch_cols=grid,
            patch_rows=grid,
        ),
        CameraIntrinsics(size, size, 4, 4, size / 2, size / 2),
        "opengl",
    )


@pytest.mark.parametrize("rotate,crop", [(False, 1.0), (True, 1.0), (True, 0.9)])
def test_registered_identity_and_self_error_preserve_inputs(rotate, crop):
    registration, pose = bridge(rotate, crop), SE3Transform.identity()
    depth = np.full((8, 8), 2.0)
    values = np.arange(1, 13, dtype=np.float64).reshape(4, 3)
    before = depth.copy(), values.copy()
    mapping = feature.correspondence(registration, registration, pose, pose, depth, depth)
    np.testing.assert_array_equal(mapping["targets"], np.arange(4))
    assert np.all(mapping["eligible"])
    result = feature.compare_features(values, values, mapping)
    assert all(row["geometry"]["relative_l2"] == 0 for row in result)
    assert all(row["geometry"]["component_rmse"] == 0 for row in result)
    np.testing.assert_array_equal(depth, before[0])
    np.testing.assert_array_equal(values, before[1])


def test_nearest_depth_half_cell_bounds_and_invalid_values():
    depth = np.array([[1.0, np.nan], [0.0, 3.0]])
    values, valid = feature.nearest_depth(
        depth, [[-0.5, 0], [-0.50001, 0], [1.49, 1], [1.5, 1], [np.nan, 0], [0, 1]]
    )
    assert values[0] == 1 and values[2] == 3
    np.testing.assert_array_equal(valid, [True, False, True, False, False, False])


@pytest.mark.parametrize(
    "target,reason",
    [
        (1.0, "behind_observed_surface"),
        (3.0, "front_of_observed_surface"),
        (0.0, "invalid_target_depth"),
    ],
)
def test_signed_depth_tails_are_excluded_without_threshold_tuning(target, reason):
    registration, pose = bridge(), SE3Transform.identity()
    mapping = feature.correspondence(
        registration, registration, pose, pose, np.full((8, 8), 2.0), np.full((8, 8), target)
    )
    assert set(mapping["statuses"]) == {reason}
    assert not np.any(mapping["eligible"])


def test_depth_tolerance_default_is_existing_libero_configuration():
    from georeuse.experiments.libero_correspondence import LiberoCameraMotionCorrespondenceConfig

    assert (
        feature.DEPTH_TOLERANCE_M
        == LiberoCameraMotionCorrespondenceConfig().target_depth_tolerance_m
    )


def test_invalid_source_behind_camera_outside_crop_and_depth_shape():
    registration, pose = bridge(), SE3Transform.identity()
    depth = np.full((8, 8), 2.0)
    invalid = feature.correspondence(registration, registration, pose, pose, depth * 0, depth)
    assert set(invalid["statuses"]) == {"invalid_source_depth"}
    behind = SE3Transform(np.eye(3), np.array([0.0, 0.0, 4.0]))
    negative = feature.correspondence(registration, registration, pose, behind, depth, depth)
    assert set(negative["statuses"]) == {"behind_camera"}
    outside = SE3Transform(np.eye(3), np.array([100.0, 0.0, 0.0]))
    excluded = feature.correspondence(registration, registration, pose, outside, depth, depth)
    assert set(excluded["statuses"]) == {"outside_target_model"}
    with pytest.raises(ValueError, match="dimensions"):
        feature.correspondence(registration, registration, pose, pose, depth[:1], depth)


def test_many_to_one_collisions_fail_closed_using_existing_plan():
    registration, pose = bridge(crop=1, grid=4), SE3Transform.identity()
    depth = np.full((8, 8), 2.0)
    # Moving the target camera backwards shrinks all projected source centers.
    target_pose = SE3Transform(np.eye(3), np.array([0.0, 0.0, -6.0]))
    mapping = feature.correspondence(
        registration, registration, pose, target_pose, depth, np.full((8, 8), 8.0)
    )
    assert mapping["collision_count"] == 16
    assert set(mapping["statuses"]) == {"target_collision"}
    assert not np.any(mapping["eligible"])


def test_metrics_and_matched_target_control_preserve_unfavorable_errors():
    np.testing.assert_allclose(feature.feature_metrics([1, 0], [0, 1])["cosine_distance"], 1)
    assert feature.feature_metrics([0, 0], [0, 0])["relative_l2"] is None
    assert feature.feature_metrics([0, 0], [1, 0])["cosine_distance"] is None
    mapping = {
        "targets": np.array([1, 0]),
        "statuses": np.array(["depth_consistent"] * 2),
        "eligible": np.array([True, True]),
        "depth_residual_m": np.zeros(2),
        "target_pixels": np.array([[1, 0], [0, 0]]),
        "source_pixels": np.array([[0, 0], [1, 0]]),
    }
    source, target = np.eye(2), np.eye(2)
    rows = feature.compare_features(source, target, mapping, candidates=[0], attention=[1])
    assert rows[0]["same_index_control"]["relative_l2"] == 0
    assert rows[0]["geometry_minus_control"]["relative_l2"] > 0
    summary = feature.summarize(rows)
    assert summary["metrics"]["relative_l2"]["geometry_worse"] == 2
    assert summary["matched_target_observations"] == 2
    assert rows[0]["pool"] == "official_remaining_source_footprint"
    assert rows[1]["pool"] == "source_attention_excluded"
    with pytest.raises(ValueError, match="partition"):
        feature.compare_features(source, target, mapping, candidates=[0], attention=[0])
    unknown = copy.deepcopy(rows)
    unknown[0]["geometry_minus_control"]["cosine_distance"] = None
    assert feature.summarize(unknown)["metrics"]["cosine_distance"]["undefined_pairs"] == 1


@pytest.mark.parametrize("source,target", [([np.nan], [1]), ([1, 2], [1]), ([], [])])
def test_feature_contracts_fail_closed(source, target):
    with pytest.raises(ValueError):
        feature.feature_metrics(source, target)


def test_actual_feature_report_contracts_if_capture_available():
    project = Path("/rhome/satyam/projects/georeuse-vla")
    root = project / "runs/stage1-joint-frame-feature-20261004-host81-gpu1-1528"
    if not root.exists():
        pytest.skip("actual joint evidence unavailable on local host")
    result = feature.analyze(
        root, project / "runs/stage1-renderer-ray-20261004-host81-gpu1-1453",
        source_archive=Path(__file__).resolve().parents[1]
        / "artifacts/remote/joint_capture_loaded_sources_20261004")
    assert result["joint_queries"] == 10 and len(result["identity_controls"]) == 20
    assert len(result["pairs"]) == 9 * 2 * 256 * 2
    assert not result["intervention_supported"] and not result["neural_kv_error_measured"]
    for stream in ("primary", "wrist"):
        for boundary in ("vision", "projected"):
            group = result["groups"][f"{stream}/{boundary}"]
            assert group["source_patch_observations"] == 9 * 256
            assert sum(group["statuses"].values()) == group["source_patch_observations"]
            rows = [
                row
                for row in result["pairs"]
                if row["stream"] == stream
                and row["boundary"] == boundary
                and row["matched_eligible"]
            ]
            assert len(rows) == group["matched_target_observations"]
            assert len({(row["target_query"], row["target_patch"]) for row in rows}) == len(rows)
            for field, statistics in group["metrics"].items():
                assert (
                    sum(statistics[name] for name in ("geometry_better", "geometry_worse", "equal"))
                    == statistics["defined_pairs"]
                )
                expected = sum(row["geometry_minus_control"][field] for row in rows) / len(rows)
                np.testing.assert_allclose(statistics["delta_mean"], expected, atol=1e-12, rtol=0)
            if stream == "primary":
                assert group["moved_observations"] == 0
                assert all(row["geometry"] == row["same_index_control"] for row in rows)


def test_actual_predict_input_and_selection_metadata_must_match():
    torch = pytest.importorskip("torch")
    pixels = torch.arange(12, dtype=torch.float32).reshape(1, 12, 1, 1)
    temporal = {
        "episode_index": 0,
        "query_index": 1,
        "model_pixel_tensor": {
            "shape": list(pixels.shape),
            "dtype": str(pixels.dtype),
            "sha256": hashlib.sha256(pixels.view(torch.uint8).numpy().tobytes()).hexdigest(),
        },
        "static_calls": [{"selected_patch_ids": [1, 2, 3]}],
    }
    frame = {"episode": 0, "query": 1}
    feature.check_query_input(temporal, frame, {"pixel_values": pixels})
    with pytest.raises(ValueError, match="vision input"):
        feature.check_query_input(temporal, frame, {"pixel_values": pixels + 1})
    selection = {
        "call_index": 0,
        "summary": {
            "stream": "primary",
            "token_offset": 1,
            "remaining_patch_ids": [1, 3],
            "remaining_token_ids": [2, 4],
            "top_attention_patch_ids": [2],
            "static_patch_count": 3,
            "remaining_patch_count": 2,
            "top_attention_count": 1,
        },
    }
    assert feature.check_selection(selection, temporal, 1, 0, "primary") == selection["summary"]
    selection["summary"]["remaining_patch_ids"] = [0, 3]
    with pytest.raises(ValueError, match="source footprint"):
        feature.check_selection(selection, temporal, 1, 0, "primary")
