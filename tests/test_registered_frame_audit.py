import json
from copy import deepcopy

import numpy as np
import pytest

from analysis import stage1_registered_frame_audit as audit
from analysis.stage1_registered_frame_audit import derived_metric_depth, sampled_calibration
from georeuse.experiments.frame_coherence_capture import CAMERAS


def state():
    return {
        "camera_names": ["primary", "wrist"],
        "cam_fovy": [45, 75],
        "cam_xmat": [np.eye(3).ravel().tolist()] * 2,
        "cam_xpos": [[1, 2, 3], [3, 2, 1]],
    }


def test_sample_calibration_camera_specific_pose_and_focal():
    saved = state()
    before = deepcopy(saved)
    for camera in ("primary", "wrist"):
        k, pose = sampled_calibration(saved, camera, 320, 240)
        i = saved["camera_names"].index(camera)
        assert k.fx == pytest.approx(120 / np.tan(saved["cam_fovy"][i] * np.pi / 360))
        np.testing.assert_array_equal(pose.rotation, np.diag([1, -1, -1]))
        np.testing.assert_array_equal(pose.translation, saved["cam_xpos"][i])
    assert saved == before


@pytest.mark.parametrize("names", [["primary", "primary"], ["other", "wrist"]])
def test_ambiguous_or_missing_camera_fails_closed(names):
    saved = state()
    saved["camera_names"] = names
    with pytest.raises(ValueError, match="identity"):
        sampled_calibration(saved, "primary", 256, 256)


@pytest.mark.parametrize("fovy", [0, 180, float("nan")])
def test_invalid_camera_angle_fails_closed(fovy):
    saved = state()
    saved["cam_fovy"][0] = fovy
    with pytest.raises(ValueError, match="field of view"):
        sampled_calibration(saved, "primary", 256, 256)


def test_private_offline_depth_derivation_preserves_normalized_input():
    coefficients = {"extent": 5, "znear": 0.01, "zfar": 10}
    depth = np.array([[[0], [0.2]], [[0.6], [1]]], dtype=np.float32)
    before = depth.copy()
    metric = derived_metric_depth(depth, coefficients)
    expected = 0.05 / (1 - depth[:, :, 0].astype(np.float64) * (1 - 0.05 / 50))
    np.testing.assert_array_equal(metric, expected)
    np.testing.assert_array_equal(depth, before)
    assert not np.shares_memory(metric, depth)


@pytest.mark.parametrize(
    "depth", [np.ones((2, 2)), np.full((2, 2, 1), 1.01), np.full((2, 2, 1), float("nan"))]
)
def test_unsupported_depth_rejected(depth):
    with pytest.raises(ValueError):
        derived_metric_depth(depth, {"extent": 5, "znear": 0.01, "zfar": 10})


@pytest.mark.parametrize("changes", [{"extent": 0}, {"znear": 10}, {"zfar": float("nan")}])
def test_bad_clipping_rejected(changes):
    with pytest.raises(ValueError):
        derived_metric_depth(
            np.zeros((2, 2, 1)), {"extent": 5, "znear": 0.01, "zfar": 10, **changes}
        )


@pytest.fixture
def saved_contract(tmp_path, monkeypatch):
    before = {
        **state(),
        "camera_names": list(CAMERAS.values()),
        "environment": 0,
        "reset_epoch": 1,
        "image_convention": "opengl",
        "time": 0.1,
        "depth_conversion": {"extent": 5, "znear": 0.01, "zfar": 10},
    }
    after = {**before, "time": 0.102}
    source = {"environment": 0, "reset_epoch": 1, "lookup_state": after, "streams": {}}
    geometry = {}
    arrays = {}
    for stream, camera in CAMERAS.items():
        origin = {
            "known": True,
            "render_sensor": camera + "_image",
            "sample_sequence": 1,
            "state_before": before,
            "state_after": before,
        }
        fresh = {**origin, "sample_sequence": 2, "state_before": after, "state_after": after}
        source["streams"][stream] = {"rgb": origin, "depth": origin}
        geometry[stream] = {
            "context": source,
            "origins": {
                "rgb": fresh,
                "depth": {"known": False, "reason": "unverified_observation_lineage"},
            },
        }
        k, pose = sampled_calibration(after, camera, 16, 16)
        arrays[f"model_raw_{stream}_rgb"] = np.zeros((16, 16, 3), dtype=np.uint8)
        arrays[f"model_raw_{stream}_normalized_depth"] = np.zeros((16, 16, 1))
        arrays[f"geometry_{stream}_intrinsics"] = k.matrix
        arrays[f"geometry_{stream}_world_from_camera"] = pose.matrix
    row = {
        "kind": "query",
        "episode": 0,
        "query": 0,
        "source_association_known": True,
        "model_sensor_origins": source,
        "geometry_sensor_origins": geometry,
        "runtime_facts": {
            "calibration_sources": {
                name: {"sha256": audit.CALIBRATION_SHA}
                for name in (
                    "get_camera_intrinsic_matrix",
                    "get_camera_extrinsic_matrix",
                )
            }
        },
    }
    (tmp_path / "exit_code.txt").write_text("0")
    logs = tmp_path / "logs"
    logs.mkdir()
    summary = {
        "georeuse_cache_mode": "off",
        "temporal_frame_protocol": "cache-epoch",
        "config": {"center_crop": True, "num_images_in_input": 2, "env_img_res": 16},
    }
    (logs / "fake-subset-summary.json").write_text(json.dumps(summary))

    def commit_row():
        (tmp_path / "frame_coherence.jsonl").write_text(
            json.dumps({"kind": "header"}) + "\n" + json.dumps(row) + "\n"
        )

    commit_row()
    monkeypatch.setattr(audit, "renderer_contract", lambda root: {"cases": []})
    monkeypatch.setattr(audit, "verified_arrays", lambda root, saved: arrays)
    return tmp_path, row, arrays, commit_row


def test_saved_audit_retains_metric_exclusion_and_feature_gate(saved_contract):
    root, _, _, _ = saved_contract
    report = audit.analyze(root, root)
    assert report["camera_samples"] == 2 and report["fresh_metric_known_samples"] == 0
    assert not report["registered_feature_errors_supported"]
    assert not report["physical_task_registration_validated"]
    assert all(not row["occlusion_validated"] for row in report["observations"])


def test_missing_calibration_pin_rejected(saved_contract):
    root, row, _, commit = saved_contract
    row["runtime_facts"]["calibration_sources"] = {}
    commit()
    with pytest.raises(ValueError, match="source pin"):
        audit.analyze(root, root)


def test_changed_fresh_convention_rejected(saved_contract):
    root, row, _, commit = saved_contract
    row["geometry_sensor_origins"]["primary"]["origins"]["rgb"]["state_before"][
        "image_convention"
    ] = "opencv"
    commit()
    with pytest.raises(ValueError, match="convention"):
        audit.analyze(root, root)


def test_fresh_pose_mismatch_rejected(saved_contract):
    root, _, arrays, _ = saved_contract
    arrays["geometry_primary_world_from_camera"][0, 3] += 0.01
    with pytest.raises(ValueError, match="witnessed camera pose"):
        audit.analyze(root, root)
