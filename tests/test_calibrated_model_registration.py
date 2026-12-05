from math import cos, sin

import numpy as np
import pytest

from georeuse.experiments.calibrated_model_registration import CalibratedModelRegistration
from georeuse.experiments.model_pixel_registration import CameraModelRegistration
from georeuse.types import CameraIntrinsics, SE3Transform


def registration(convention="opengl", rotate=True, crop=0.9, shape=(320, 240)):
    width, height = shape
    return CalibratedModelRegistration(
        CameraModelRegistration(width, height, rotate, crop_area=crop),
        CameraIntrinsics(width, height, 210, 215, width / 2, height / 2),
        convention,
    )


@pytest.mark.parametrize("convention", ["opengl", "opencv"])
@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("crop", [1.0, 0.9])
def test_composition_matches_independent_cv_ray_and_world_roundtrip(convention, rotate, crop):
    contract = registration(convention, rotate, crop)
    model = np.array([[6.5, 20.5], [111.5, 111.5], [216.5, 202.5]])
    depths = np.array([0.7, 1.2, 3.5])
    raw = np.array([contract.samples.model_to_raw(*pixel) for pixel in model])
    expected_cv = raw + 0.5
    if convention == "opengl":
        expected_cv[:, 1] = contract.samples.raw_height - raw[:, 1] - 0.5
    np.testing.assert_allclose(contract.model_to_cv(model), expected_cv)
    np.testing.assert_allclose(contract.raw_to_cv(raw), expected_cv)
    np.testing.assert_allclose(contract.cv_to_raw(expected_cv), raw)
    np.testing.assert_allclose(contract.cv_to_model(expected_cv), model)
    k = contract.cv_intrinsics
    expected_rays = np.column_stack(
        ((expected_cv[:, 0] - k.cx) / k.fx, (expected_cv[:, 1] - k.cy) / k.fy, np.ones(len(model)))
    )
    angle = 0.19
    pose = SE3Transform(
        np.array([[cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]]),
        np.array([0.1, -0.2, 0.3]),
    )
    expected_world = pose.transform_points(expected_rays * depths[:, None])
    np.testing.assert_allclose(contract.backproject_model(model, depths, pose), expected_world)
    homogeneous = np.column_stack((model, np.ones(len(model))))
    np.testing.assert_allclose(
        homogeneous @ np.linalg.inv(contract.model_intrinsic_matrix).T, expected_rays, atol=1e-12
    )
    projection = contract.project_world(expected_world, pose)
    np.testing.assert_allclose(projection.pixels, model, atol=1e-12)
    np.testing.assert_allclose(projection.depth_m, depths)
    assert np.all(projection.in_bounds)


def test_both_camera_corner_centers_rotation_and_half_open_crop_bounds():
    for camera_shape in ((256, 256), (320, 240)):
        bridge = registration(shape=camera_shape)
        width, height = camera_shape
        raw = np.array([[0, 0], [width - 1, height - 1]])
        np.testing.assert_array_equal(
            bridge.raw_to_cv(raw), [[0.5, height - 0.5], [width - 0.5, 0.5]]
        )
        patch = np.array([bridge.samples.raw_patch_center(i) for i in range(256)])
        model = bridge.cv_to_model(bridge.raw_to_cv(patch))
        assert np.all(bridge.model_in_bounds(model))
        np.testing.assert_array_equal(
            bridge.model_in_bounds([[-0.5, -0.5], [223.5, 0], [0, -0.500001], [0, 223.5]]),
            [True, False, False, False],
        )
        assert not np.any(bridge.model_in_bounds(bridge.cv_to_model(bridge.raw_to_cv(raw))))


def test_sensor_row_reversal_composes_to_same_cv_coordinate():
    opengl = registration(rotate=False, crop=1)
    opencv = registration("opencv", rotate=False, crop=1)
    raw = np.array([[0, 0], [18.5, 33.25], [319, 239]])
    flipped = raw.copy()
    flipped[:, 1] = 239 - flipped[:, 1]
    np.testing.assert_allclose(opengl.raw_to_cv(raw), opencv.raw_to_cv(flipped))


def test_projection_excludes_behind_camera_and_outside_model_crop():
    bridge = registration()
    pose = SE3Transform.identity()
    projection = bridge.project_world([[0, 0, -1], [0, 0, 0], [10, 0, 1], [0, 0, 1]], pose)
    np.testing.assert_array_equal(projection.in_bounds, [False, False, False, True])
    assert np.all(np.isnan(projection.pixels[:2]))


def test_inputs_and_calibration_matrices_are_not_mutated():
    bridge = registration()
    pixels = np.array([[6.5, 6.5], [111.5, 111.5]])
    depths = np.array([0.7, 1.2])
    before = pixels.copy(), depths.copy()
    pose = SE3Transform.identity()
    bridge.backproject_model(pixels, depths, pose)
    bridge.cv_from_raw[:] = 0
    bridge.model_intrinsic_matrix[:] = 0
    np.testing.assert_array_equal(pixels, before[0])
    np.testing.assert_array_equal(depths, before[1])
    assert bridge.cv_from_raw[0, 0] == 1


@pytest.mark.parametrize("invalid", [None, "unknown", "OpenGL"])
def test_unknown_image_convention_fails_closed(invalid):
    with pytest.raises(ValueError, match="convention"):
        registration(invalid)


def test_bad_dimensions_and_nonfinite_calibration_fails_closed():
    samples = CameraModelRegistration(256, 256, True)
    for k in (
        CameraIntrinsics(320, 256, 200, 200, 160, 128),
        CameraIntrinsics(256, 256, float("nan"), 200, 128, 128),
    ):
        with pytest.raises(ValueError):
            CalibratedModelRegistration(samples, k, "opengl")


def test_bad_samples_depths_and_pose_fail_closed():
    bridge = registration()
    for pixels in ([[1, float("nan")]], [1, 2], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            bridge.model_to_cv(pixels)
    for depth in ([0], [-1], [float("inf")], [1, 2]):
        with pytest.raises(ValueError):
            bridge.backproject_model([[0, 0]], depth, SE3Transform.identity())
    with pytest.raises(ValueError, match="pose"):
        bridge.backproject_model([[0, 0]], [1], np.eye(4))
