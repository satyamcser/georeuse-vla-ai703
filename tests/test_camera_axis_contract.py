from pathlib import Path

import pytest

from analysis.stage1_camera_axis_contract import ROBOSUITE_REL, _literal_assignment, audit


def test_pinned_camera_source_contract():
    root = Path("/rhome/satyam/projects/georeuse-vla")
    if not (root / ROBOSUITE_REL / "utils/camera_utils.py").is_file():
        pytest.skip("Pinned project source required")
    result = audit(root)
    assert result["default_source_convention"] == "opengl"
    assert len(result["sensor_cases"]) == 8
    assert all(item["buffers_unmutated"] for item in result["sensor_cases"])
    for item in result["sensor_cases"]:
        assert item["rgb_expected_exact"] and item["depth_expected_exact"]
        expected = 0 if item["convention"] == "opengl" else item["height"] - 1
        assert item["first_row_original_index"] == expected
    for item in result["calibration_cases"]:
        assert item["max_pinhole_roundtrip_error_px"] < 1e-10


def test_duplicate_macro_assignments_rejected(tmp_path):
    source = tmp_path / "macros.py"
    source.write_text('IMAGE_CONVENTION = "opengl"\nIMAGE_CONVENTION = "opencv"\n')
    with pytest.raises(ValueError, match="one literal assignment"):
        _literal_assignment(source, "IMAGE_CONVENTION")
