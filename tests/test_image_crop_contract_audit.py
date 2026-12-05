from pathlib import Path

import pytest

from analysis.stage1_image_crop_contract_audit import audit


def test_actual_pinned_crop_affine_sampling_and_identity_control():
    source = Path(
        "/rhome/satyam/projects/georeuse-vla/third_party/"
        "vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/"
        "experiments/robot/openvla_utils.py"
    )
    if not source.is_file():
        pytest.skip("Requires actual pinned server preprocessing source")
    result = audit(source)
    assert result["identity_control_max_error_px"] < 1e-4
    assert result["affine_sampling_max_error_px"] < 1e-4
    assert 5 < result["max_patch_center_x_displacement_px"] < 6
    assert len(result["cropped_patch_center_x_first_row"]) == 16


def test_unsupported_crop_source_fails_closed(tmp_path):
    pytest.importorskip("tensorflow")
    source = tmp_path / "unsupported.py"
    source.write_text("OPENVLA_IMAGE_SIZE = 224\n")
    with pytest.raises(ValueError, match="Unique"):
        audit(source)
