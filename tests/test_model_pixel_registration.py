from math import inf, nan, sqrt

import pytest

from georeuse.experiments.model_pixel_registration import CameraModelRegistration


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("crop", [1.0, 0.9, 0.5])
@pytest.mark.parametrize("shape", [(256, 256), (320, 240)])
def test_sample_coordinate_reference_and_ray_inverse(rotate, crop, shape):
    width, height = shape
    registration = CameraModelRegistration(width, height, rotate, crop_area=crop)
    for model_x, model_y in [(0.0, 0.0), (223.0, 223.0), (6.5, 20.5), (111.5, 111.5)]:
        expected = []
        for model_coord, raw_size in [(model_x, width), (model_y, height)]:
            # TF crop endpoints followed by inverse resize half-pixel centers.
            policy_coord = 223 * (1 - sqrt(crop)) / 2 + model_coord * sqrt(crop)
            oriented = (policy_coord + 0.5) * raw_size / 224 - 0.5
            expected.append(raw_size - 1 - oriented if rotate else oriented)
        raw = registration.model_to_raw(model_x, model_y)
        assert raw == pytest.approx(expected, abs=1e-10)
        assert registration.raw_to_model(*raw) == pytest.approx((model_x, model_y), abs=1e-10)
        fx, fy, cx, cy = 210.0, 215.0, width / 2, height / 2
        model_k = registration.pinhole_matrix(fx, fy, cx, cy)
        raw_ray = ((raw[0] - cx) / fx, (raw[1] - cy) / fy)
        model_ray = ((model_x - model_k[0][2]) / model_k[0][0],
                     (model_y - model_k[1][2]) / model_k[1][1])
        assert model_ray == pytest.approx(raw_ray, abs=1e-10)


def test_rotation_and_patch_cells_for_both_cameras():
    for _camera in ("primary", "wrist"):
        direct = CameraModelRegistration(224, 224, False, crop_area=1.0)
        rotated = CameraModelRegistration(224, 224, True, crop_area=1.0)
        assert direct.raw_patch_center(0) == (6.5, 6.5)
        assert rotated.raw_patch_center(0) == (216.5, 216.5)
        for patch in range(256):
            assert direct.model_patch_id(*direct.raw_patch_center(patch)) == patch
            assert direct.raw_patch_center(patch) == rotated.raw_patch_center(255 - patch)
        assert direct.model_patch_id(-0.5, -0.5) == 0
        assert direct.model_patch_id(13.5, 0) == 1
        assert direct.model_patch_id(223.5, 0) is None
        assert direct.model_patch_id(0, -0.50001) is None


def test_crop_excludes_raw_corner_and_preserves_optical_center():
    registration = CameraModelRegistration(256, 256, True)
    assert registration.model_patch_id(*registration.raw_to_model(0, 0)) is None
    assert registration.raw_to_model(127.5, 127.5) == pytest.approx((111.5, 111.5))
    matrix = registration.pinhole_matrix(200, 200, 127.5, 127.5)
    assert matrix[0][0] < 0 and matrix[1][1] < 0


@pytest.mark.parametrize("changes", [
    {"crop_area": 0}, {"crop_area": 1.01}, {"crop_area": nan},
    {"raw_width": 0}, {"raw_height": True}, {"policy_width": 1},
    {"model_width": 225}, {"rotate_180": 1},
])
def test_unsupported_registration_fails_closed(changes):
    arguments = {"raw_width": 256, "raw_height": 256, "rotate_180": True, **changes}
    with pytest.raises(ValueError):
        CameraModelRegistration(**arguments)


def test_bad_pixel_or_calibration_fails_closed():
    registration = CameraModelRegistration(256, 256, True)
    for value in (nan, inf):
        for operation in (registration.raw_to_model, registration.model_to_raw,
                          registration.model_patch_id):
            with pytest.raises(ValueError):
                operation(value, 0)
    for patch in (-1, 256, True):
        with pytest.raises(ValueError):
            registration.raw_patch_center(patch)
    with pytest.raises(ValueError):
        registration.pinhole_matrix(-1, 200, 127.5, 127.5)
