import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from analysis import stage1_joint_capture_report as report
from georeuse.experiments.frame_coherence_capture import CAMERAS
from georeuse.experiments.sensor_origin_observer import fingerprint
from georeuse.experiments.temporal_frame_protocol import image_fingerprint

torch = pytest.importorskip("torch")


def test_explicit_frozen_loaded_source_witness_hash_and_path_guards(tmp_path):
    root, archive = tmp_path / "run", tmp_path / "archive"
    (root / "logs").mkdir(parents=True)
    (archive / "repo").mkdir(parents=True)
    source = archive / "repo/frozen.py"
    source.write_text("captured source")
    pin = {"path": "/rhome/satyam/projects/georeuse-vla/repo/frozen.py",
           "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    (root / "capture.jsonl").write_text(json.dumps({"loaded_sources": {"frozen": pin}}) + "\n")
    (root / "logs/joint_renderer_device.json").write_text(
        json.dumps({"device": {"verified_before_context": True}}))
    assert report.loaded_pins(root, source_archive=archive)["files"] == {pin["path"]: pin["sha256"]}
    with pytest.raises(FileNotFoundError):
        report.loaded_pins(root)
    source.write_text("changed source")
    with pytest.raises(ValueError, match="hash mismatch"):
        report.loaded_pins(root, source_archive=archive)
    pin["path"] = "/rhome/satyam/projects/georeuse-vla/../external.py"
    (root / "capture.jsonl").write_text(json.dumps(pin) + "\n")
    with pytest.raises(ValueError, match="Invalid loaded source"):
        report.loaded_pins(root, source_archive=archive)


@pytest.fixture
def sample(tmp_path):
    arrays = {}
    for stream in CAMERAS:
        arrays[f"query_{stream}_rgb"] = np.full((2, 2, 3), 7, dtype=np.uint8)
        arrays[f"geometry_{stream}_depth_m"] = np.ones((2, 2), dtype=np.float64)
    path = tmp_path / "frames.npz"
    np.savez(path, **arrays)
    fresh = {}
    for stream, camera in CAMERAS.items():
        fresh[stream] = {
            "origins": {
                "rgb": {"known": True},
                "depth": {
                    "known": True,
                    "conversion_lineage": {
                        "camera": camera,
                        "kind": "normalized_to_metric_depth",
                        "output_fingerprint": json.loads(
                            json.dumps(fingerprint(arrays[f"geometry_{stream}_depth_m"]))
                        ),
                    },
                },
            }
        }
    frame = {
        "episode": 0,
        "query": 0,
        "succeeded": True,
        "source_association_known": True,
        "input_images_unchanged": True,
        "geometry_complete": True,
        "actions": {"sha256": "action"},
        "array_file": path.name,
        "array_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "array_fingerprints": {name: image_fingerprint(value) for name, value in arrays.items()},
        "model_sensor_origins": {
            "streams": {
                stream: {"rgb": {"known": True}, "depth": {"known": True}} for stream in CAMERAS
            }
        },
        "geometry_sensor_origins": fresh,
    }
    slot = {
        "episode": 0,
        "query": 0,
        "succeeded": True,
        "input_images_unchanged": True,
        "envelope_association_known": True,
        "returned_cache": True,
        "actions": frame["actions"],
        "current_images": [image_fingerprint(arrays[f"query_{stream}_rgb"]) for stream in CAMERAS],
        "frame_references": [{"episode": 0, "query": 0, "camera": stream} for stream in CAMERAS],
    }
    tensors = {
        "pixel_values": torch.ones(1, 12, 2, 2),
        "vision": torch.ones(1, 4, 3),
        "projected": torch.ones(1, 4, 5),
    }
    tensor_path = tmp_path / "features.pt"
    torch.save(tensors, tensor_path)
    boundary = {
        "episode": 0,
        "query": 0,
        "succeeded": True,
        "evidence": copy.deepcopy(
            {
                name: slot[name]
                for name in (
                    "current_images",
                    "frame_references",
                )
            }
        ),
        "tensor_file": tensor_path.name,
        "tensor_sha256": hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
        "tensor_layouts": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in tensors.items()
        },
    }
    return tmp_path, frame, slot, boundary


def test_joint_reference_binding_verifies_both_cameras_and_conversion(sample):
    root, frame, slot, boundary = sample
    result = report.verify_join(root, [frame], [slot], [boundary], patches=2)
    assert result["queries"] == 1 and result["joint_camera_samples"] == 2
    assert all(row["same_query_frame_feature_bound"] for row in result["samples"])


@pytest.mark.parametrize(
    "change",
    [
        "identity",
        "count",
        "failed",
        "association",
        "image",
        "camera",
        "unknown_depth",
        "conversion",
        "tensor",
        "duplicate",
    ],
)
def test_joint_binding_rejects_unproven_or_changed_evidence(sample, change):
    root, frame, slot, boundary = sample
    frames, slots, boundaries = [frame], [slot], [boundary]
    if change == "identity":
        boundary["query"] = 1
    elif change == "count":
        slots = []
    elif change == "failed":
        frame["succeeded"] = False
    elif change == "association":
        slot["envelope_association_known"] = False
    elif change == "image":
        boundary["evidence"]["current_images"][0]["sha256"] = "wrong"
    elif change == "camera":
        slot["frame_references"].reverse()
        boundary["evidence"]["frame_references"].reverse()
    elif change == "unknown_depth":
        frame["geometry_sensor_origins"]["wrist"]["origins"]["depth"]["known"] = False
    elif change == "conversion":
        frame["geometry_sensor_origins"]["primary"]["origins"]["depth"]["conversion_lineage"][
            "output_fingerprint"
        ][-1] = "wrong"
    elif change == "tensor":
        boundary["tensor_sha256"] = "wrong"
    else:
        frames *= 2
        slots *= 2
        boundaries *= 2
    with pytest.raises(ValueError):
        report.verify_join(root, frames, slots, boundaries, patches=2)


def test_tensor_loader_rejects_external_or_nonfinite_state(sample):
    root, _, _, boundary = sample
    boundary["tensor_file"] = "../features.pt"
    with pytest.raises(ValueError, match="sibling"):
        report.load_tensors(root, boundary)
    boundary["tensor_file"] = "features.pt"
    tensors = torch.load(root / "features.pt", weights_only=True)
    tensors["vision"][0, 0, 0] = float("nan")
    torch.save(tensors, root / "features.pt")
    boundary["tensor_sha256"] = hashlib.sha256((root / "features.pt").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="finite"):
        report.load_tensors(root, boundary)


def test_actual_joint_capture_report_if_available():
    project = Path("/rhome/satyam/projects/georeuse-vla")
    root = project / "runs/stage1-joint-frame-feature-20261004-host81-gpu1-1528"
    if not root.exists():
        pytest.skip("actual capture unavailable on local host")
    result = report.analyze(
        root,
        project / "runs/stage1-renderer-ray-20261004-host81-gpu1-1453",
        project / "runs/stage1-vision-projector-shadow-20261003-host81-gpu1-2111",
        source_archive=Path(__file__).resolve().parents[1]
        / "artifacts/remote/joint_capture_loaded_sources_20261004",
    )
    assert result["joint"]["queries"] == 10
    assert result["joint"]["joint_camera_samples"] == 20
    assert result["origins"]["known_paired_sensor_origins"] == 20
    assert result["registration"]["fresh_metric_known_samples"] == 20
    assert result["same_query_frame_feature_lineage_validated"]
    assert not result["intervention_supported"]
