from collections import OrderedDict
from functools import wraps
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from analysis.stage1_observation_sampling_contract import TaggedSimulation, load_contract
from georeuse.experiments.sensor_origin_observer import install_sensor_origin_observer


@pytest.fixture
def camera_env():
    root = Path("/rhome/satyam/projects/georeuse-vla")
    if not (root / "third_party").is_dir():
        pytest.skip("Actual pinned Observable and camera sensor archive required")
    _, namespace, base, sensors, timestep = load_contract(root)

    def build():
        sim = TaggedSimulation(timestep)
        env = SimpleNamespace(
            sim=sim, model_timestep=timestep, _observables=OrderedDict(), _obs_cache={}
        )
        env._update_observables = MethodType(base["_update_observables"], env)
        env._get_observations = MethodType(base["_get_observations"], env)
        for camera in ("agentview", "robot0_eye_in_hand"):
            functions, names = sensors["_create_camera_sensors"](env, camera, 2, 2, True, None)
            for name, function in zip(names, functions, strict=True):
                env._observables[name] = namespace["Observable"](name, function)
        return env

    return build


def install(env, state_reader=None):
    return install_sensor_origin_observer(
        True,
        env._observables,
        {f"{camera}_image": f"{camera}_depth" for camera in ("agentview", "robot0_eye_in_hand")},
        state_reader or (lambda: {"time": env.sim.data.time, "tick": env.sim.tick}),
    )


def sample(env):
    return env._get_observations(force_update=True)


def test_disabled_does_not_inspect_any_argument():
    assert install_sensor_origin_observer(False, object(), object(), object()) is None


def test_rgb_depth_share_render_origin_not_depth_call_time(camera_env):
    env = camera_env()
    observer = install(env)
    env.sim.step()
    images = sample(env)
    image = observer.lookup("agentview_image", images["agentview_image"])
    depth = observer.lookup("agentview_depth", images["agentview_depth"])
    assert image["known"] and depth["known"]
    assert image["sample_sequence"] == depth["sample_sequence"]
    assert depth["render_sensor"] == "agentview_image"
    old_time = depth["state_before"]["time"]
    env.sim.step()
    observable = env._observables["agentview_depth"]
    renders = env.sim.render_calls
    observable.update(0.002, env._obs_cache, force=True)
    later_depth = observer.lookup("agentview_depth", observable.obs)
    assert later_depth["state_before"]["time"] == old_time
    assert later_depth["sample_sequence"] == depth["sample_sequence"]
    assert env.sim.render_calls == renders
    assert not image["physical_registration_validated"]
    observer.close()


def test_unsampled_value_retains_original_origin_and_identity(camera_env):
    env = camera_env()
    observer = install(env)
    image = sample(env)["agentview_image"]
    origin = observer.lookup("agentview_image", image)
    env.sim.step()
    observable = env._observables["agentview_image"]
    observable.update(0.002, env._obs_cache)
    assert observable.obs is image
    assert observer.lookup("agentview_image", image) == origin
    observer.close()


@pytest.mark.parametrize("kind", ["copy", "view", "mutation", "replacement", "reset"])
def test_unknown_lineage_fails_closed(camera_env, kind):
    env = camera_env()
    observer = install(env)
    image = sample(env)["agentview_image"]
    observable = env._observables["agentview_image"]
    if kind == "copy":
        image = image.copy()
    elif kind == "view":
        image = image.view()
    elif kind == "mutation":
        image[0, 0, 0] += 1
    elif kind == "replacement":
        env._observables["agentview_image"] = camera_env()._observables["agentview_image"]
    else:
        observable.reset()
    assert not observer.lookup("agentview_image", image)["known"]
    if kind == "reset":
        assert not observer.lookup("agentview_depth", env._observables["agentview_depth"].obs)[
            "known"
        ]
    observer.close()


def test_stale_shared_depth_cache_is_unknown(camera_env):
    env = camera_env()
    observer = install(env)
    sample(env)
    env._obs_cache["agentview_depth"] = env._obs_cache["agentview_depth"].copy()
    observable = env._observables["agentview_depth"]
    observable.update(0.002, env._obs_cache, force=True)
    assert not observer.lookup("agentview_depth", observable.obs)["known"]
    observer.close()


@pytest.mark.parametrize("transform", ["filter", "corrupter", "delayer", "sensor"])
def test_reconfigured_transform_output_unchanged_but_unknown(camera_env, transform):
    env = camera_env()
    observer = install(env)
    sample(env)
    observable = env._observables["agentview_image"]
    if transform == "sensor":
        original = observable._sensor

        @wraps(original)
        def replacement(cache):
            return original(cache)

        observable.set_sensor(replacement)
    elif transform == "delayer":
        observable.set_delayer(lambda: float(np.random.uniform(0, 0.01)))
    else:
        getattr(observable, f"set_{transform}")(lambda value: value + 3)
    observable.update(0.002, env._obs_cache, force=True)
    assert not observer.lookup("agentview_image", observable.obs)["known"]
    if transform in ("filter", "corrupter"):
        assert np.all(observable.obs == env.sim.data.time + 3)
    observer.close()


def test_partial_failure_invalidates_without_claiming_rollback(camera_env):
    env = camera_env()
    observer = install(env)
    sample(env)
    observable = env._observables["agentview_image"]
    sensor = observable._sensor

    def failing(value):
        raise RuntimeError("after render, before assignment")

    observable.set_filter(failing)
    with pytest.raises(RuntimeError, match="after render"):
        observable.update(0.002, env._obs_cache, force=True)
    assert observable._sensor is sensor
    assert not observer.lookup("agentview_image", observable.obs)["known"]
    assert not observer.lookup("agentview_depth", env._observables["agentview_depth"].obs)["known"]
    assert observer.events[-1]["reason"] == "partial_failed_update"
    observer.close()


def test_metadata_failure_preserves_sensor_and_output(camera_env):
    env = camera_env()

    def broken_reader():
        raise RuntimeError("passive metadata unavailable")

    observer = install(env, broken_reader)
    images = sample(env)
    assert np.all(images["agentview_image"] == env.sim.data.time)
    assert not observer.lookup("agentview_image", images["agentview_image"])["known"]
    observer.close()


def test_install_preflight_nesting_restore_and_other_owner(camera_env):
    env = camera_env()
    sensors = {name: value._sensor for name, value in env._observables.items()}
    observer = install(env)
    with pytest.raises(ValueError, match="already owns"):
        install(env)
    observable = env._observables["agentview_depth"]

    def later_hook(*args, **kwargs):
        return None

    observable.update = later_hook
    observer.close()
    observer.close()
    assert observable.update is later_hook
    for name, value in env._observables.items():
        assert value._sensor is sensors[name]
        if name != "agentview_depth":
            assert "update" not in vars(value)
        assert "reset" not in vars(value)


def test_output_objects_sampling_counters_and_rng_equivalent(camera_env):
    reference, observed = camera_env(), camera_env()
    observer = install(observed)
    state = np.random.get_state()
    for tick in range(60):
        for env in (reference, observed):
            env.sim.step()
            env._update_observables(force=tick % 8 == 0)
        for name in reference._observables:
            expected, actual = reference._observables[name], observed._observables[name]
            np.testing.assert_array_equal(expected.obs, actual.obs)
            for field in ("_sampled", "_current_delay", "_time_since_last_sample"):
                assert getattr(expected, field) == getattr(actual, field)
            assert observed._get_observations()[name] is actual.obs
        assert reference.sim.render_calls == observed.sim.render_calls
        assert reference.sim.forward_calls == observed.sim.forward_calls == 0
        assert reference.sim.data.time == observed.sim.data.time
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])
    observer.close()


def test_origin_snapshot_is_private(camera_env):
    env = camera_env()
    state = {"pose": [1, 2, 3]}
    observer = install(env, lambda: state)
    image = sample(env)["agentview_image"]
    state["pose"][0] = 99
    origin = observer.lookup("agentview_image", image)
    assert origin["state_before"]["pose"] == [1, 2, 3]
    origin["state_before"]["pose"][0] = 100
    observer.events[0]["state_before"]["pose"][0] = 200
    assert observer.lookup("agentview_image", image)["state_before"]["pose"] == [1, 2, 3]
    observer.close()


def test_wrong_camera_pair_rejected_without_installing(camera_env):
    env = camera_env()
    with pytest.raises(ValueError, match="closure mapping"):
        install_sensor_origin_observer(
            True,
            env._observables,
            {"agentview_image": "robot0_eye_in_hand_depth"},
            lambda: {},
        )
    assert all("update" not in vars(value) for value in env._observables.values())


def test_decorated_sensor_replacement_rejected_at_install(camera_env):
    env = camera_env()
    observable = env._observables["agentview_image"]
    original = observable._sensor

    @wraps(original)
    def wrapper(cache):
        return original(cache)

    observable.set_sensor(wrapper)
    with pytest.raises(ValueError, match="sensor source"):
        install(env)
    assert all("update" not in vars(value) for value in env._observables.values())


def test_rng_using_unsupported_delayer_still_equivalent(camera_env):
    reference, observed = camera_env(), camera_env()
    for env in (reference, observed):
        env._observables["agentview_image"].set_delayer(lambda: np.random.uniform(0, 0.01))
    observer = install(observed)
    saved_state = np.random.get_state()
    try:
        start = np.random.get_state()
        reference_image = sample(reference)["agentview_image"]
        expected_state = np.random.get_state()
        np.random.set_state(start)
        actual_image = sample(observed)["agentview_image"]
        actual_state = np.random.get_state()
        np.testing.assert_array_equal(reference_image, actual_image)
        np.testing.assert_array_equal(expected_state[1], actual_state[1])
        assert expected_state[2:] == actual_state[2:]
        assert not observer.lookup("agentview_image", actual_image)["known"]
    finally:
        observer.close()
        np.random.set_state(saved_state)


def test_failed_reset_invalidates_without_changing_error(camera_env):
    env = camera_env()
    observable = env._observables["agentview_image"]

    def failed_delay():
        raise RuntimeError("partial reset")

    observer = install(env)
    image = sample(env)["agentview_image"]
    observable.set_delayer(failed_delay)
    with pytest.raises(RuntimeError, match="partial reset"):
        observable.reset()
    assert not observer.lookup("agentview_image", image)["known"]
    observer.close()
