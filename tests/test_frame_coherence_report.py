import hashlib
import json

import numpy as np
import pytest

from analysis.stage1_frame_coherence_report import analyze, differences, verified_arrays
from georeuse.experiments.temporal_frame_protocol import image_fingerprint


def test_unsigned_difference_does_not_wrap():
    result = differences(np.array([0, 255], np.uint8), np.array([255, 0], np.uint8))
    assert result["max_absolute"] == 255 and result["mean_absolute"] == 255
    assert result["different_elements"] == 2 and not result["exact_equal"]


def test_invalid_shapes_and_nonfinite_values_rejected():
    with pytest.raises(ValueError, match="shapes"):
        differences(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="Nonfinite"):
        differences(np.array([np.nan]), np.zeros(1))


def test_array_hash_and_key_validation(tmp_path):
    path = tmp_path / "private.npz"
    arrays = {"rgb": np.arange(6).reshape(2, 3)}
    np.savez_compressed(path, **arrays)
    row = {"array_file": path.name, "array_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "array_fingerprints": {key: image_fingerprint(value) for key, value in arrays.items()}}
    assert np.array_equal(verified_arrays(tmp_path, row)["rgb"], arrays["rgb"])
    row["array_fingerprints"]["rgb"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="fingerprint"):
        verified_arrays(tmp_path, row)
    row["array_sha256"] = "wrong"
    with pytest.raises(ValueError, match="file hash"):
        verified_arrays(tmp_path, row)


def test_array_reference_cannot_escape_run_root(tmp_path):
    with pytest.raises(ValueError, match="sibling"):
        verified_arrays(tmp_path, {"array_file": "../outside.npz"})


def test_complete_report_and_reference_identity_guard(tmp_path):
    root, reference = tmp_path / "run", tmp_path / "reference"
    root.mkdir()
    reference.mkdir()
    (root / "exit_code.txt").write_text("0\n")
    rgb = np.zeros((2, 2, 3), np.uint8)
    arrays = {}
    for stream in ("primary", "wrist"):
        arrays.update({f"model_raw_{stream}_rgb": rgb,
                       f"query_{stream}_rgb": rgb,
                       f"geometry_{stream}_rgb": rgb + 1,
                       f"model_raw_{stream}_normalized_depth": np.zeros((2, 2, 1)),
                       f"geometry_{stream}_depth_m": np.ones((2, 2)) * .01})
    archive = root / "query.npz"
    np.savez_compressed(archive, **arrays)
    facts = {"sim_time": 1., "sim_qpos": [], "sim_qvel": [], "sim_cam_xpos": [],
             "sim_cam_xmat": [], "image_convention": "opengl",
             "depth_conversion": {"extent": 1., "znear": .01, "zfar": 10.}}
    actions = image_fingerprint(np.zeros((1, 7)))
    row = {"episode": 0, "query": 0, "succeeded": True, "source_association_known": True,
           "array_file": archive.name,
           "array_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
           "array_fingerprints": {key: image_fingerprint(value) for key, value in arrays.items()},
           "preparation_runtime_facts": facts, "runtime_facts": facts, "actions": actions}
    (root / "frame_coherence.jsonl").write_text(
        json.dumps({"kind": "header"}) + "\n" + json.dumps(row) + "\n")
    slot = {"kind": "query", "episode": 0, "query": 0, "actions": actions,
            "current_images": [image_fingerprint(rgb), image_fingerprint(rgb)]}
    for directory in (root, reference):
        (directory / "cache_slots.jsonl").write_text(json.dumps(slot) + "\n")
    result = analyze(root, reference)
    assert result["rgb_equal_samples"] == 0 and result["depth_equal_samples"] == 2
    assert result["reference_action_hash_equal"] == 1
    assert not result["physical_registration_validated"]
    slot["query"] = 1
    (reference / "cache_slots.jsonl").write_text(json.dumps(slot) + "\n")
    with pytest.raises(ValueError, match="identities"):
        analyze(root, reference)
