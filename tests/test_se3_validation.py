import numpy as np
import pytest

from analysis.stage1_pose_validation_cpu_benchmark import configurations, verify
from georeuse.types import SE3Transform


def test_se3_validation_matches_preserved_numpy_reference():
    checked, accepted = verify()
    assert checked == 472
    assert accepted == 232


@pytest.mark.parametrize("layout", ["readonly", "strided", "fortran"])
def test_se3_validation_does_not_modify_borrowed_float64_arrays(layout):
    rotation = np.eye(3, dtype=np.float64)
    translation = np.array([0.7, -0.2, 1.5], dtype=np.float64)
    if layout == "readonly":
        rotation.setflags(write=False)
        translation.setflags(write=False)
    elif layout == "strided":
        rotation = np.ascontiguousarray(np.eye(3)[:, ::-1])[:, ::-1]
        translation = translation[::-1]
    else:
        rotation = np.asfortranarray(rotation)
    original_rotation, original_translation = rotation.copy(), translation.copy()
    pose = SE3Transform(rotation=rotation, translation=translation)
    assert pose.rotation is rotation
    assert pose.translation is translation
    np.testing.assert_array_equal(rotation, original_rotation)
    np.testing.assert_array_equal(translation, original_translation)


def test_se3_equivalence_covers_valid_and_invalid_inputs():
    assert len(list(configurations())) == 472
