import functools
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from baselines.vla_cache.run_libero_subset_eval import (
    _install_frame_coherence_trace,
    _validate_frame_coherence_args,
    parse_args,
)
from georeuse.experiments import frame_coherence_capture as capture_module
from georeuse.experiments import vla_cache_rollout_geometry as geometry_module


def test_disabled_integration_does_not_inspect_objects():
    assert _install_frame_coherence_trace(object(), object(), None) is None
    _validate_frame_coherence_args(SimpleNamespace(frame_coherence_trace=None))


def test_trace_cli_default_and_explicit_gate(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "--openvla-oft-dir", ".",
                        "--pretrained-checkpoint", ".", "--local-log-dir", "."])
    args = parse_args()
    assert args.frame_coherence_trace is None
    args.frame_coherence_trace = "frames.jsonl"
    with pytest.raises(ValueError, match="official/cache-epoch"):
        _validate_frame_coherence_args(args)
    args.use_vla_cache = True
    args.temporal_frame_protocol = "cache-epoch"
    args.vla_cache_geometry_trace = "geometry.jsonl"
    _validate_frame_coherence_args(args)
    args.georeuse_cache_mode = "kv-transport-inline-filter"
    with pytest.raises(ValueError):
        _validate_frame_coherence_args(args)


@pytest.mark.parametrize("enabled", [False, True])
def test_existing_capture_once_outer_query_and_reverse_restoration(tmp_path, monkeypatch, enabled):
    events = []
    raw = {f"{camera}_image": np.full((4, 4, 3), index, np.uint8)
           for index, camera in enumerate(capture_module.CAMERAS.values())}
    calibration = {camera: {"intrinsics": np.eye(3), "world_from_camera": np.eye(4)}
                   for camera in capture_module.CAMERAS.values()}
    captured = {camera: (raw, calibration, SimpleNamespace(
        rgb=raw[f"{camera}_image"], depth_m=np.ones((4, 4)),
    )) for camera in capture_module.CAMERAS.values()}
    env = object()

    def existing_capture(actual_env, **kwargs):
        assert actual_env is env
        events.append("existing-refresh")
        if enabled:
            assert controller.active is not None
        return captured

    monkeypatch.setattr(geometry_module, "_capture_calibrated_frames", existing_capture)
    monkeypatch.setattr(capture_module, "pin_frame_sources", lambda upstream: {"test": True})
    monkeypatch.setattr(capture_module, "passive_geometry_runtime_facts",
                        lambda actual_env: {"image_convention": "opengl"})
    tracer = geometry_module.SameFrameGeometryTracer(trace_path=tmp_path / "geometry.jsonl")
    tracer.set_env(env, camera_height=4, camera_width=4)
    tracer._query_index = 0
    output = (np.zeros((8, 7)), {}, [], {})

    def prepare(obs, resize_size):
        return {"full_image": obs["agentview_image"].copy(),
                "wrist_image": obs["robot0_eye_in_hand_image"].copy()}, None

    def geometry_action(*args, **kwargs):
        frames = tracer._capture_current_frames()
        assert frames["primary"] is captured["agentview"][2]
        events.append("action")
        return output

    # Stand in for the existing slot/temporal wrappers; both forward image objects.
    @functools.wraps(geometry_action)
    def inner_action(*args, **kwargs):
        events.append("slot-temporal")
        forwarded = (*args[:2], dict(args[2]), *args[3:])
        return geometry_action(*forwarded, **kwargs)

    upstream = SimpleNamespace(prepare_observation=prepare, get_action=inner_action)
    controller = _install_frame_coherence_trace(
        upstream, tracer, tmp_path / "frames.jsonl" if enabled else None,
    )
    try:
        obs = upstream.prepare_observation(raw, 4)[0]
        assert upstream.get_action(None, None, obs, "task", last_caches=None) is output
    finally:
        if controller is not None:
            tracer.geometry_capture_observer = None
            controller.close()
    assert events == ["slot-temporal", "existing-refresh", "action"]
    assert upstream.get_action is inner_action and upstream.prepare_observation is prepare
    if enabled:
        row = json.loads((tmp_path / "frames.jsonl").read_text().splitlines()[1])
        assert row["source_association_known"] and row["geometry_query"] == 0
        assert row["raw_geometry_rgb_equal"] == {"primary": True, "wrist": True}
        assert not row["physical_registration_validated"]


def test_passive_runtime_facts_do_not_call_simulator_or_sensors(monkeypatch):
    def sensor():
        raise AssertionError("No additional sensor access")

    macros = SimpleNamespace(IMAGE_CONVENTION="opengl")
    monkeypatch.setitem(sys.modules, "robosuite.macros", macros)
    monkeypatch.setitem(sys.modules, "robosuite.utils.camera_utils", SimpleNamespace())
    monkeypatch.setattr(capture_module, "_source_pin", lambda value: {"sha256": "test"})
    observables = {f"{camera}_{suffix}": SimpleNamespace(_sensor=sensor)
                   for camera in capture_module.CAMERAS.values() for suffix in ("image", "depth")}
    qpos = np.array([1., 2.])
    env = SimpleNamespace(env=SimpleNamespace(_observables=observables),
                          sim=SimpleNamespace(data=SimpleNamespace(time=3., qpos=qpos,
                                                                  qvel=np.zeros(2))))
    facts = capture_module.passive_geometry_runtime_facts(env)
    qpos[:] = 5
    assert facts["image_convention"] == "opengl" and facts["sim_qpos"] == [1., 2.]
    assert len(facts["sensor_sources"]) == 4
    assert "get_camera_intrinsic_matrix" in facts["unknown_fields"]
    assert "sim_cam_xpos" in facts["unknown_fields"]
    assert "depth_extent" in facts["unknown_fields"]


def test_passive_camera_pose_and_depth_scalars_are_private(monkeypatch):
    monkeypatch.setitem(sys.modules, "robosuite.macros", None)
    model = SimpleNamespace(camera_names=("agentview", "robot0_eye_in_hand"),
                            stat=SimpleNamespace(extent=2.),
                            vis=SimpleNamespace(map=SimpleNamespace(znear=.01, zfar=10.)))
    positions = np.ones((2, 3))
    env = SimpleNamespace(env=SimpleNamespace(), sim=SimpleNamespace(
        model=model, data=SimpleNamespace(cam_xpos=positions, cam_xmat=np.zeros((2, 9)),
                                         time=1., qpos=np.zeros(2), qvel=np.zeros(2))))
    facts = capture_module.passive_geometry_runtime_facts(env)
    positions[:] = 9
    assert facts["sim_cam_xpos"] == [[1., 1., 1.], [1., 1., 1.]]
    assert facts["depth_conversion"] == {"extent": 2., "znear": .01, "zfar": 10.}
    assert facts["sim_camera_names"] == list(model.camera_names)
