import json
import sys
from collections import OrderedDict
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from analysis.stage1_observation_sampling_contract import TaggedSimulation, load_contract
from baselines.vla_cache.run_libero_subset_eval import (
    _install_frame_coherence_trace,
    _install_sensor_origin_trace,
    _validate_sensor_origin_args,
    parse_args,
)
from georeuse.experiments import frame_coherence_capture as capture_module
from georeuse.experiments.sensor_origin_trace import (
    install_sensor_origin_trace,
    passive_sensor_state,
)


@pytest.fixture
def env_factory():
    root = Path("/rhome/satyam/projects/georeuse-vla")
    if not (root / "third_party").is_dir():
        pytest.skip("Actual pinned Observable/camera sensor archive required")
    _, namespace, base, sensors, timestep = load_contract(root)

    def build():
        sim = TaggedSimulation(timestep)
        sim.model = SimpleNamespace(
            camera_names=("agentview", "robot0_eye_in_hand"), cam_fovy=np.array([45.0, 45.0]),
            stat=SimpleNamespace(extent=2.0),
            vis=SimpleNamespace(map=SimpleNamespace(znear=0.01, zfar=10.0)),
        )
        sim.data.qpos = np.zeros(2)
        sim.data.qvel = np.zeros(2)
        sim.data.cam_xpos = np.zeros((2, 3))
        sim.data.cam_xmat = np.tile(np.eye(3).reshape(1, 9), (2, 1))
        owner = SimpleNamespace(
            sim=sim,
            _obs_cache={},
            _observables=OrderedDict(),
            model_timestep=timestep,
            reset_calls=0,
            fail_reset=False,
        )
        for name in ("_update_observables", "_get_observations"):
            setattr(owner, name, MethodType(base[name], owner))
        owner._create_camera_sensors = MethodType(sensors["_create_camera_sensors"], owner)

        def rebuild():
            owner._observables = OrderedDict()
            owner._obs_cache = {}
            for camera in ("agentview", "robot0_eye_in_hand"):
                functions, names = owner._create_camera_sensors(camera, 2, 2, True, None)
                for name, function in zip(names, functions, strict=True):
                    owner._observables[name] = namespace["Observable"](name, function)

        def reset():
            owner.reset_calls += 1
            rebuild()
            result = owner._get_observations(force_update=True)
            if owner.fail_reset:
                raise RuntimeError("partial environment reset")
            return result

        rebuild()
        owner.reset = reset
        return SimpleNamespace(env=owner, sim=sim)

    return build


def make_upstream(env):
    result = (env, "task")

    def create(*args, **kwargs):
        return result

    return SimpleNamespace(get_libero_env=create), result


def test_disabled_and_cli_default_noop(monkeypatch):
    assert install_sensor_origin_trace(object(), None) is None
    assert _install_sensor_origin_trace(object(), None) is None
    _validate_sensor_origin_args(SimpleNamespace(sensor_origin_trace=None))
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "--openvla-oft-dir", ".", "--pretrained-checkpoint", ".", "--local-log-dir", "."],
    )
    args = parse_args()
    assert args.sensor_origin_trace is None
    args.sensor_origin_trace = "origins.jsonl"
    with pytest.raises(ValueError, match="frame-coherence"):
        _validate_sensor_origin_args(args)
    args.frame_coherence_trace = "frames.jsonl"
    _validate_sensor_origin_args(args)


def test_reset_reconstruction_unknown_then_actual_sample_known(env_factory, tmp_path):
    env = env_factory()
    upstream, expected = make_upstream(env)
    original_factory, original_reset = upstream.get_libero_env, env.env.reset
    controller = install_sensor_origin_trace(upstream, tmp_path / "origins.jsonl")
    try:
        assert upstream.get_libero_env() is expected
        old_registry = env.env._observables
        initial = env.env.reset()
        assert env.env.reset_calls == 1 and env.env._observables is not old_registry
        origins = controller.origins(initial)
        assert origins["reset_epoch"] == 1 and origins["registry_known"]
        assert not origins["streams"]["primary"]["rgb"]["known"]
        # Stand in for an existing init-state/wait-step force; not an observer call.
        current = env.env._get_observations(force_update=True)
        origins = controller.origins(current)
        for stream in ("primary", "wrist"):
            assert origins["streams"][stream]["rgb"]["known"]
            assert origins["streams"][stream]["depth"]["known"]
            assert origins["streams"][stream]["rgb"]["state_before"]["reset_epoch"] == 1
        assert all("update" not in vars(observable) for observable in old_registry.values())
    finally:
        controller.close()
    assert upstream.get_libero_env is original_factory and env.env.reset is original_reset
    assert all("update" not in vars(value) for value in env.env._observables.values())
    rows = [json.loads(line) for line in (tmp_path / "origins.jsonl").read_text().splitlines()]
    assert sum(row["kind"] == "observer_installed" for row in rows) == 2


def test_unobserved_registry_replacement_and_alias_unknown(env_factory, tmp_path):
    env = env_factory()
    upstream, _ = make_upstream(env)
    controller = install_sensor_origin_trace(upstream, tmp_path / "origins.jsonl")
    try:
        upstream.get_libero_env()
        raw = env.env._get_observations(force_update=True)
        assert controller.origins(raw)["streams"]["primary"]["rgb"]["known"]
        copied = dict(raw, agentview_image=raw["agentview_image"].copy())
        assert not controller.origins(copied)["streams"]["primary"]["rgb"]["known"]
        env.env._observables = dict(env.env._observables)
        assert not controller.origins(raw)["registry_known"]
    finally:
        controller.close()


def test_failed_reset_does_not_claim_rollback_and_next_reset_recovers(env_factory, tmp_path):
    env = env_factory()
    upstream, _ = make_upstream(env)
    controller = install_sensor_origin_trace(upstream, tmp_path / "origins.jsonl")
    try:
        upstream.get_libero_env()
        raw = env.env._get_observations(force_update=True)
        env.env.fail_reset = True
        with pytest.raises(RuntimeError, match="partial environment"):
            env.env.reset()
        assert not controller.origins(raw)["registry_known"]
        env.env.fail_reset = False
        env.env.reset()
        current = env.env._get_observations(force_update=True)
        assert controller.origins(current)["streams"]["primary"]["rgb"]["known"]
        assert controller.reset_epoch == 2
    finally:
        controller.close()


def test_nested_controller_and_later_reset_owner_not_overwritten(env_factory, tmp_path):
    env = env_factory()
    upstream, _ = make_upstream(env)
    controller = install_sensor_origin_trace(upstream, tmp_path / "origins.jsonl")
    with pytest.raises(ValueError, match="already installed"):
        install_sensor_origin_trace(upstream, tmp_path / "second.jsonl")
    upstream.get_libero_env()

    def later_reset():
        return None

    env.env.reset = later_reset
    controller.close()
    controller.close()
    assert env.env.reset is later_reset
    assert not (tmp_path / "second.jsonl").exists()


def test_new_environment_restores_previous_hooks(env_factory, tmp_path):
    first, second = env_factory(), env_factory()
    original_reset = first.env.reset
    environments = iter((first, second))
    upstream = SimpleNamespace(get_libero_env=lambda: (next(environments), "task"))
    controller = install_sensor_origin_trace(upstream, tmp_path / "origins.jsonl")
    try:
        upstream.get_libero_env()
        upstream.get_libero_env()
        assert first.env.reset is original_reset
        assert all("update" not in vars(value) for value in first.env._observables.values())
        assert controller.env is second and controller.environment == 1
    finally:
        controller.close()


def test_passive_state_reads_private_arrays_without_sim_calls(env_factory):
    env = env_factory()
    before = env.sim.render_calls, env.sim.forward_calls, env.sim.tick
    state = passive_sensor_state(env)
    env.sim.data.cam_xpos[:] = 12
    assert state["cam_xpos"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert (env.sim.render_calls, env.sim.forward_calls, env.sim.tick) == before
    assert not state["physical_registration_validated"]


@pytest.mark.parametrize("converted_depth", [False, True])
def test_query_origins_bind_before_existing_refresh_and_preserve_outputs(
    env_factory,
    tmp_path,
    monkeypatch,
    converted_depth,
):
    env = env_factory()
    upstream, _ = make_upstream(env)
    result = (np.ones((8, 7)), {}, [], {})

    def prepare(raw, resize_size):
        return {
            "full_image": raw["agentview_image"].copy(),
            "wrist_image": raw["robot0_eye_in_hand_image"].copy(),
        }, None

    tracer = SimpleNamespace(_env=env, geometry_capture_observer=None)

    def action(*args, **kwargs):
        fresh = env.env._get_observations(force_update=True)
        calibration = {"intrinsics": np.eye(3), "world_from_camera": np.eye(4)}
        captured = {}
        for camera in capture_module.CAMERAS.values():
            observation = dict(fresh)
            metric_depth = fresh[f"{camera}_depth"][:, :, 0].astype(np.float64, copy=True)
            if converted_depth:
                observation[f"{camera}_depth"] = metric_depth
            captured[camera] = (
                observation,
                calibration,
                SimpleNamespace(
                    rgb=observation[f"{camera}_image"],
                    depth_m=metric_depth,
                ),
            )
        tracer.geometry_capture_observer(captured, env, 0)
        return result

    upstream.prepare_observation, upstream.get_action = prepare, action
    monkeypatch.setattr(capture_module, "pin_frame_sources", lambda runner: {})
    monkeypatch.setattr(capture_module, "passive_geometry_runtime_facts", lambda env: {})
    origins = _install_sensor_origin_trace(upstream, tmp_path / "origins.jsonl")
    capture = _install_frame_coherence_trace(
        upstream,
        tracer,
        tmp_path / "frames.jsonl",
        sensor_origin_reader=origins.origins,
    )
    try:
        upstream.get_libero_env()
        raw = env.env._get_observations(force_update=True)
        env.sim.step()
        renders_before = env.sim.render_calls
        observation = upstream.prepare_observation(raw, 2)[0]
        assert upstream.get_action(None, None, observation, "task", last_caches=None) is result
        assert env.sim.render_calls - renders_before == 2
    finally:
        tracer.geometry_capture_observer = None
        capture.close()
        origins.close()
    row = json.loads((tmp_path / "frames.jsonl").read_text().splitlines()[1])
    assert row["source_association_known"] and row["episode"] == row["query"] == 0
    for stream in ("primary", "wrist"):
        model = row["model_sensor_origins"]["streams"][stream]
        fresh = row["geometry_sensor_origins"][stream]["origins"]
        assert model["rgb"]["known"] and fresh["rgb"]["known"]
        assert model["rgb"]["state_before"]["time"] < fresh["rgb"]["state_before"]["time"]
        assert model["rgb"]["sample_sequence"] == model["depth"]["sample_sequence"]
        assert fresh["depth"]["known"] is not converted_depth
        if not converted_depth:
            assert fresh["rgb"]["sample_sequence"] == fresh["depth"]["sample_sequence"]
    assert not row["physical_registration_validated"]


def test_existing_capture_conversion_witness_then_reset_unknown(env_factory, tmp_path, monkeypatch):
    from georeuse.experiments import libero_correspondence as correspondence

    env = env_factory()
    upstream, _ = make_upstream(env)
    controller = install_sensor_origin_trace(upstream, tmp_path / "origins.jsonl")
    monkeypatch.setattr(correspondence, "extract_camera_calibration", lambda *args, **kwargs: {
        camera: {"intrinsics": np.eye(3), "world_from_camera": np.eye(4)}
        for camera in capture_module.CAMERAS.values()
    })
    # The tagged synthetic renderer emits depth counters, not normalized depth.
    original_render = env.sim.render

    def normalized_render(*args, **kwargs):
        rgb, depth = original_render(*args, **kwargs)
        return rgb, np.full_like(depth, 0.5)

    env.sim.render = normalized_render
    try:
        upstream.get_libero_env()
        calls = env.sim.render_calls
        captured = correspondence._capture_calibrated_frames(
            env, camera_names=tuple(capture_module.CAMERAS.values()),
            camera_height=2, camera_width=2, timestamp_s=0,
            metric_depth_observer=controller.record_metric_depth,
        )
        assert env.sim.render_calls - calls == 2
        for stream, camera in capture_module.CAMERAS.items():
            observation, _, frame = captured[camera]
            origins = controller.origins(observation)["streams"][stream]
            assert origins["depth"]["known"]
            assert origins["depth"]["sample_sequence"] == origins["rgb"]["sample_sequence"]
            assert origins["depth"]["conversion_lineage"]["camera"] == camera
            np.testing.assert_array_equal(frame.depth_m, observation[f"{camera}_depth"])
            copy = dict(observation)
            copy[f"{camera}_depth"] = observation[f"{camera}_depth"].copy()
            assert not controller.origins(copy)["streams"][stream]["depth"]["known"]
        env.env.reset()
        for stream, camera in capture_module.CAMERAS.items():
            assert not controller.origins(captured[camera][0])["streams"][stream]["depth"]["known"]
    finally:
        controller.close()
