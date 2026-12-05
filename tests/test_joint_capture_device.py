import json
from types import SimpleNamespace

import pytest

from georeuse.experiments import joint_capture_device as device


def args(root):
    return SimpleNamespace(
        vision_boundary_trace="vision",
        frame_coherence_trace="frames",
        sensor_origin_trace="origins",
        local_log_dir=root / "logs",
    )


def test_joint_guard_disabled_does_not_inspect_paths_environment_or_devices():
    assert device.guard_joint_capture_device(object()) is None
    options = SimpleNamespace(vision_boundary_trace=None)
    assert device.guard_joint_capture_device(options) is None


@pytest.mark.parametrize("cuda,egl", [("", ""), ("1,2", "1"), ("1", "0")])
def test_joint_guard_rejects_ambiguous_or_different_selection(tmp_path, monkeypatch, cuda, egl):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda)
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", egl)
    with pytest.raises(ValueError, match="matching physical"):
        device.guard_joint_capture_device(args(tmp_path))


@pytest.fixture
def binding(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "1")
    monkeypatch.setattr(device, "ROOT", tmp_path)
    monkeypatch.setattr(device, "_OWNED_MANIFESTS", {})
    source = tmp_path / "fake_loaded_source.py"
    source.write_text("# synthetic source pin\n")
    events = []
    egl = object()
    monkeypatch.setattr(device.inspect, "getfile", lambda value: str(source))
    monkeypatch.setattr(device.subprocess, "check_output", lambda *a, **k: "GPU-physical1\n")
    monkeypatch.setattr(device, "check_foreign_compute", lambda uuid: events.append(("idle", uuid)))
    monkeypatch.setattr(device, "import_module", lambda name: SimpleNamespace(EGL=egl))

    def verify(actual, selected, uuid):
        assert actual is egl and selected == 1 and uuid == "GPU-physical1"
        events.append(("verify", uuid))
        return {
            "physical_uuid": uuid,
            "cuda_visibility_ordinal": 0,
            "verified_before_context": True,
        }

    monkeypatch.setattr(device, "verify_egl_device", verify)
    return args(tmp_path), events


def test_joint_guard_records_uuid_and_source_pins_without_context_creation(binding):
    options, events = binding
    result = device.guard_joint_capture_device(options)
    assert events == [("idle", "GPU-physical1"), ("verify", "GPU-physical1")]
    assert result["device"]["verified_before_context"]
    assert len(result["loaded_sources"]) == 3
    assert json.loads((options.local_log_dir / "joint_renderer_device.json").read_text()) == result
    path = options.local_log_dir / "joint_renderer_device.json"
    original = path.read_bytes()
    assert device.guard_joint_capture_device(options) == result
    assert path.read_bytes() == original
    assert events[-2:] == [("idle", "GPU-physical1"), ("verify", "GPU-physical1")]


@pytest.mark.parametrize("change", ["unowned", "tampered", "missing", "source"])
def test_joint_guard_reimport_rejects_changed_evidence(binding, change):
    options, _ = binding
    device.guard_joint_capture_device(options)
    path = options.local_log_dir / "joint_renderer_device.json"
    if change == "unowned":
        device._OWNED_MANIFESTS.clear()
    elif change == "tampered":
        path.write_text("{}")
    elif change == "missing":
        path.unlink()
    else:
        (options.local_log_dir.parent / "fake_loaded_source.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="overwrite|changed"):
        device.guard_joint_capture_device(options)


def test_uuid_verification_failure_does_not_write_success_manifest(binding, monkeypatch):
    options, _ = binding

    def failure(*args):
        raise ValueError("UUID mismatch")

    monkeypatch.setattr(device, "verify_egl_device", failure)
    with pytest.raises(ValueError, match="mismatch"):
        device.guard_joint_capture_device(options)
    assert not (options.local_log_dir / "joint_renderer_device.json").exists()


def test_evaluator_joint_import_checks_device_after_contained_import(tmp_path, monkeypatch):
    import logging

    from baselines.vla_cache import run_libero_subset_eval as runner

    original = logging.FileHandler.__init__
    upstream = object()
    events = []

    def load(name):
        assert logging.FileHandler.__init__ is not original
        events.append("contained_import")
        return upstream

    def guard(options):
        assert logging.FileHandler.__init__ is original
        events.append("device_guard")

    monkeypatch.setattr(runner, "import_module", load)
    monkeypatch.setattr(device, "guard_joint_capture_device", guard)
    options = args(tmp_path)
    assert runner._import_upstream(options) is upstream
    assert runner._import_upstream(options) is upstream
    assert events == ["contained_import", "device_guard"] * 2
