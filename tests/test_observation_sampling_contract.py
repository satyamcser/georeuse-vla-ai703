from pathlib import Path

import pytest

from analysis.stage1_observation_sampling_contract import (
    audit,
    load_contract,
    run_case,
    saved_state_audit,
)


@pytest.fixture
def pinned_contract():
    root = Path("/rhome/satyam/projects/georeuse-vla")
    if not (root / "third_party").is_dir():
        pytest.skip("Pinned project archive required")
    return load_contract(root)


def test_pinned_step_returns_cached_samples(pinned_contract):
    _, namespace, base, sensors, timestep = pinned_contract
    case = run_case(namespace, base, sensors, timestep, 20, None)
    assert len(case["events"]) == 32
    assert case["max_ordinary_lag_s"] > 0
    assert all(row["ordinary_sensor_tag"] <= row["sim_time"] for row in case["events"])


def test_forced_refresh_updates_without_clock_step(pinned_contract):
    _, namespace, base, sensors, timestep = pinned_contract
    case = run_case(namespace, base, sensors, timestep, 20, 8)
    forced = [row for row in case["events"] if "forced_sensor_tag" in row]
    assert len(forced) == 4
    for row in forced:
        assert row["clock_unchanged_by_force"] and row["rgb_depth_tag_equal"]
        assert row["forced_sensor_tag"] == row["sim_time"]
        assert row["render_calls_added_by_force"] == 2
        assert row["timer_before_force"] != row["timer_after_force"]


def test_tagged_audit_is_explicitly_not_real_sensor_age(pinned_contract):
    result = audit(Path("/rhome/satyam/projects/georeuse-vla"))
    assert len(result["cases"]) == 9 and result["forced_events"] == 108
    assert not result["real_renderer_or_runtime_sensor_ages_measured"]
    assert set(result["source_pins"]) == {"base", "observables", "sensors", "renderer", "macros"}


def test_get_observations_without_force_does_not_sample(pinned_contract):
    from collections import OrderedDict
    from types import SimpleNamespace

    _, _, base, _, _ = pinned_contract
    updates = []
    env = SimpleNamespace(
        _observables=OrderedDict(), _update_observables=lambda force: updates.append(force)
    )
    base["_get_observations"](env, force_update=False)
    assert not updates
    base["_get_observations"](env, force_update=True)
    assert updates == [True]


def test_saved_current_calibration_matches_sim_pose_not_raw_epoch():
    root = Path("/rhome/satyam/projects/georeuse-vla/runs/") / (
        "stage1-frame-coherence-20261004-host81-gpu1-0455"
    )
    if not root.is_dir():
        pytest.skip("Completed private frame evidence required")
    result = saved_state_audit(root)
    assert len(result["observations"]) == 20
    assert all(row["calibration_vs_passive_sim_cv_pose"]["max_absolute"] == 0
               for row in result["observations"])
    assert not result["model_raw_sensor_pose_epoch_determined"]
