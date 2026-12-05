from types import SimpleNamespace

import numpy as np
import pytest

from georeuse.experiments.libero_correspondence import (
    LiberoCameraMotionCorrespondenceConfig,
    LiberoCameraMotionSweepConfig,
    TokenCorrespondenceSummary,
    _capture_calibrated_frames,
    _metric_depth_from_normalized,
    summarize_token_correspondence,
    sweep_row_from_summary,
)
from georeuse.experiments.vla_cache_static_probe import summarize_static_patch_alignment
from georeuse.geometry import TokenCorrespondence


def test_libero_camera_motion_config_validates_grid() -> None:
    with pytest.raises(ValueError, match="token grid"):
        LiberoCameraMotionCorrespondenceConfig(token_grid_rows=0)


def test_libero_camera_motion_sweep_config_validates_shifts() -> None:
    with pytest.raises(ValueError, match="camera_shift_x_m"):
        LiberoCameraMotionSweepConfig(camera_shift_x_m=())


def test_summarize_token_correspondence_counts_moved_tokens() -> None:
    correspondence = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.array(
            [[0.0, 0.0], [4.0, 0.0], [8.0, 0.0], [12.0, 0.0]],
            dtype=np.float64,
        ),
        target_pixels=np.array(
            [[0.0, 0.0], [8.0, 0.0], [np.nan, np.nan], [12.0, 4.0]],
            dtype=np.float64,
        ),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )

    summary = summarize_token_correspondence(correspondence)

    assert summary.source_token_count == 4
    assert summary.valid_correspondences == 3
    assert summary.moved_token_count == 1
    assert summary.same_token_count == 2
    assert summary.unique_target_token_count == 3
    assert summary.mean_pixel_displacement_px == pytest.approx(8.0 / 3.0)


def test_sweep_row_from_summary_preserves_metrics() -> None:
    row = sweep_row_from_summary(
        sweep_index=2,
        camera_shift_m=(0.03, 0.0, 0.0),
        summary=TokenCorrespondenceSummary(
            source_token_count=256,
            valid_correspondences=105,
            valid_correspondence_rate=105 / 256,
            moved_token_count=10,
            moved_token_rate=10 / 105,
            same_token_count=95,
            unique_target_token_count=103,
            mean_pixel_displacement_px=2.3,
            median_pixel_displacement_px=1.7,
            max_pixel_displacement_px=5.2,
        ),
    )

    assert row.sweep_index == 2
    assert row.camera_shift_m == (0.03, 0.0, 0.0)
    assert row.valid_correspondence_rate == pytest.approx(105 / 256)
    assert row.moved_token_rate == pytest.approx(10 / 105)
    assert row.same_token_count == 95
    assert row.image_token_retention_rate == pytest.approx(95 / 105)
    assert row.image_token_false_miss_rate == pytest.approx(10 / 105)
    assert row.geometry_recoverable_moved_token_rate == pytest.approx(10 / 256)


def test_summarize_static_patch_alignment_flags_moved_and_invalid_tokens() -> None:
    correspondence = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )

    summary = summarize_static_patch_alignment(
        selected_static_patches=[0, 1, 2],
        correspondence=correspondence,
    )

    assert summary.source_token_count == 4
    assert summary.selected_static_count == 3
    assert summary.geometry_valid_count == 3
    assert summary.same_token_valid_count == 2
    assert summary.moved_token_valid_count == 1
    assert summary.selected_same_token_valid_count == 1
    assert summary.selected_moved_token_count == 1
    assert summary.selected_invalid_count == 1
    assert summary.selected_same_token_precision == pytest.approx(1 / 3)
    assert summary.selected_moved_or_invalid_rate == pytest.approx(2 / 3)
    assert summary.same_token_recall == pytest.approx(1 / 2)


def test_capture_calibrated_frames_batches_observation_refresh(monkeypatch) -> None:
    camera_names = ("agentview", "robot0_eye_in_hand")

    class FakeInnerEnv:
        def __init__(self) -> None:
            self.calls = 0

        def _get_observations(self, *, force_update: bool) -> dict[str, np.ndarray]:
            assert force_update
            self.calls += 1
            observation = {}
            for camera_name in camera_names:
                observation[f"{camera_name}_image"] = np.zeros((2, 2, 3), dtype=np.uint8)
                observation[f"{camera_name}_depth"] = np.ones((2, 2, 1), dtype=np.float64)
            return observation

    class FakeEnv:
        def __init__(self) -> None:
            self.env = FakeInnerEnv()
            self.sim = SimpleNamespace(model=SimpleNamespace(
                stat=SimpleNamespace(extent=2.0),
                vis=SimpleNamespace(map=SimpleNamespace(znear=0.5, zfar=1.0)),
            ))

    def fake_extract_camera_calibration(
        _env,
        *,
        camera_names: tuple[str, ...],
        camera_height: int,
        camera_width: int,
    ) -> dict[str, object]:
        assert camera_height == 2
        assert camera_width == 2
        intrinsics = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        return {
            camera_name: {
                "intrinsics": intrinsics.tolist(),
                "world_from_camera": np.eye(4).tolist(),
            }
            for camera_name in camera_names
        }

    monkeypatch.setattr(
        "georeuse.experiments.libero_correspondence.extract_camera_calibration",
        fake_extract_camera_calibration,
    )
    env = FakeEnv()

    captured = _capture_calibrated_frames(
        env,
        camera_names=camera_names,
        camera_height=2,
        camera_width=2,
        timestamp_s=3.0,
    )

    assert env.env.calls == 1
    assert set(captured) == set(camera_names)
    for camera_name, (_observation, _calibration, frame) in captured.items():
        assert frame.metadata["camera_name"] == camera_name
        assert frame.timestamp_s == 3.0
        np.testing.assert_allclose(frame.depth_m, np.full((2, 2), 2.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "readonly"])
@pytest.mark.parametrize("frustum", [(0.01, 10.0, 2.0), (0.02, 100.0, 1.0), (0.1, 1.0, 0.7)])
def test_metric_depth_preserves_pinned_formula_and_sensor_storage(dtype, layout, frustum):
    near, far, extent = frustum
    sim = SimpleNamespace(model=SimpleNamespace(
        stat=SimpleNamespace(extent=extent),
        vis=SimpleNamespace(map=SimpleNamespace(znear=near, zfar=far)),
    ))
    values = np.random.default_rng(703).uniform(0.0, 1.0, (8, 12)).astype(dtype)
    values.flat[0], values.flat[-1] = 0.0, 1.0
    if layout == "strided":
        values = values[:, ::-1]
    elif layout == "readonly":
        values.setflags(write=False)
    before = values.copy()
    reference = np.asarray(values, dtype=np.float64)
    near, far = near * extent, far * extent
    expected = near / (1.0 - reference * (1.0 - near / far))
    actual = _metric_depth_from_normalized(sim, values)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(values, before)
    assert actual.dtype == np.float64
    assert not np.shares_memory(actual, values)


@pytest.mark.parametrize("value", [-1.0, 1.01, np.nan, np.inf, -np.inf])
def test_metric_depth_rejects_invalid_normalized_depth(value):
    with pytest.raises(AssertionError):
        _metric_depth_from_normalized(object(), np.array([[value]]))
