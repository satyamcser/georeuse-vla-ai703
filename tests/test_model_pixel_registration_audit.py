from pathlib import Path

import pytest

from analysis.stage1_model_pixel_registration_audit import audit


def _source_root():
    processor_rel = (
        "cache/huggingface/modules/transformers_modules/"
        "openvla-7b-oft-finetuned-libero-spatial/processing_prismatic.py"
    )
    local = Path("artifacts/remote/processor_registration_sources_20261003")
    if (local / processor_rel).is_file():
        return local
    remote = Path("/rhome/satyam/projects/georeuse-vla")
    if (remote / processor_rel).is_file():
        return remote
    pytest.skip("Requires mirrored or remote OpenVLA processor source")


def test_processor_registration_contract_and_crop_gap():
    pytest.importorskip("tensorflow")
    result = audit(_source_root())
    contract = result["processor_contract"]
    assert contract["image_resize_strategy"] == "resize-naive"
    assert contract["preprocessor_resize_size"] == [[224, 224], [224, 224]]
    assert contract["model_concatenates_camera_patches"]
    assert result["patch_layout"]["token_order"].startswith("primary patches")
    no_rotation = result["crop_resize_vs_current_full_grid_no_rotation"]
    assert 2.0 < no_rotation["mean_x_abs_px"] < 8.0
    assert 4.0 < no_rotation["max_x_abs_px"] < 12.0
    rotated = result["crop_resize_vs_current_full_grid_with_existing_180_rotation"]
    assert rotated["mean_l2_px"] > 100.0


def test_missing_processor_source_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit(tmp_path)
