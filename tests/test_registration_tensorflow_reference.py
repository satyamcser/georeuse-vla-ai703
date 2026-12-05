from pathlib import Path

import pytest

from analysis.stage1_registration_tensorflow_reference import UPSTREAM_REL, _extract, audit


def test_actual_tensorflow_registration_reference():
    pytest.importorskip("tensorflow")
    root = Path("/rhome/satyam/projects/georeuse-vla")
    if not (root / UPSTREAM_REL / "libero/libero_utils.py").exists():
        pytest.skip("Pinned remote CPU preprocessing environment required")
    result = audit(root)
    assert len(result["crop_checks"]) == 3
    assert len(result["pipeline_checks"]) == 18
    assert result["crop_max_error_px"] < 1e-4
    # Filtered coordinate fields are a sample convention check, not an exact ray map.
    assert result["pipeline_patch_max_coordinate_error_px"] < 0.1
    assert {item["camera"] for item in result["pipeline_checks"]} == {"primary", "wrist"}
    assert all(item["rotation_exact"] for item in result["pipeline_checks"])


def test_reference_extraction_rejects_duplicate_pinned_functions(tmp_path):
    path = tmp_path / "duplicate.py"
    path.write_text("def crop(): pass\ndef crop(): pass\n")
    with pytest.raises(ValueError, match="exactly once"):
        _extract(path, {"crop"}, {})
