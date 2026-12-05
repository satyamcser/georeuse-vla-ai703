"""Execute pinned observation scheduling with tagged CPU samples, not a renderer."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np

from analysis.stage1_camera_axis_contract import ROBOSUITE_REL, _extract, _literal_assignment
from analysis.stage1_frame_coherence_report import differences, verified_arrays


def load_contract(root):
    paths = {
        "base": root / ROBOSUITE_REL / "environments/base.py",
        "observables": root / ROBOSUITE_REL / "utils/observables.py",
        "sensors": root / ROBOSUITE_REL / "environments/robot_env.py",
        "renderer": root / ROBOSUITE_REL / "utils/binding_utils.py",
        "macros": root / ROBOSUITE_REL / "macros.py",
    }
    tree = ast.parse(paths["observables"].read_text())
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.ClassDef) and node.name == "Observable")
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id in ("NO_CORRUPTION", "NO_FILTER", "NO_DELAY")
                for target in node.targets
            )
        )
        or (isinstance(node, ast.FunctionDef) and node.name == "sensor")
    ]
    namespace = {"np": np}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(paths["observables"]), "exec"),
        namespace,
    )
    base = _extract(
        paths["base"],
        {"step", "_get_observations", "_update_observables"},
        {"np": np, "OrderedDict": OrderedDict, "macros": SimpleNamespace(CONCATENATE_IMAGES=False)},
        class_name="MujocoEnv",
    )
    sensors = _extract(
        paths["sensors"],
        {"_create_camera_sensors"},
        {
            "np": np,
            "sensor": namespace["sensor"],
            "macros": SimpleNamespace(IMAGE_CONVENTION="opengl"),
            "IMAGE_CONVENTION_MAPPING": {"opengl": 1, "opencv": -1},
        },
        class_name="RobotEnv",
    )
    step_ast = ast.parse(paths["sensors"].read_text())
    camera_sampling_uses_control_freq = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Observable"
        and any(
            keyword.arg == "sampling_rate"
            and ast.dump(keyword.value)
            == ast.dump(ast.parse("self.control_freq", mode="eval").body)
            for keyword in node.keywords
        )
        for node in ast.walk(step_ast)
    )
    if not camera_sampling_uses_control_freq:
        raise ValueError("Pinned camera sampling-rate contract changed")
    return (
        paths,
        namespace,
        base,
        sensors,
        _literal_assignment(paths["macros"], "SIMULATION_TIMESTEP"),
    )


class TaggedSimulation:
    """A deterministic CPU clock/tag source; no MuJoCo, images or physical dynamics."""

    def __init__(self, timestep):
        self.dt = timestep
        self.tick = 0
        self.data = SimpleNamespace(time=0.0)
        self.render_calls = 0
        self.forward_calls = 0

    def step(self):
        self.tick += 1
        self.data.time = self.tick * self.dt

    def forward(self):
        self.forward_calls += 1

    def render(self, **kwargs):
        self.render_calls += 1
        tag = self.data.time
        return np.full((2, 2, 3), tag), np.full((2, 2), tag)


def run_case(namespace, base, sensors, timestep, rate, refresh_every):
    sim = TaggedSimulation(timestep)
    env = SimpleNamespace(
        sim=sim,
        control_timestep=1.0 / rate,
        model_timestep=timestep,
        _observables=OrderedDict(),
        _obs_cache={},
        done=False,
        timestep=0,
        cur_time=0.0,
        viewer=None,
        renderer="mujoco",
        viewer_get_obs=False,
        _pre_action=lambda action, policy_step: None,
        _post_action=lambda action: (0.0, False, {}),
    )
    for name, function in base.items():
        if name in ("step", "_update_observables", "_get_observations"):
            setattr(env, name, MethodType(function, env))
    for camera in ("agentview", "robot0_eye_in_hand"):
        functions, names = sensors["_create_camera_sensors"](env, camera, 2, 2, True, None)
        for name, sensor in zip(names, functions, strict=True):
            env._observables[name] = namespace["Observable"](name, sensor, sampling_rate=rate)
    events = []
    for control_step in range(1, 33):
        ordinary = env.step(np.zeros(7))[0]
        cached_tag = float(ordinary["agentview_image"][0, 0, 0])
        row = {
            "control_step": control_step,
            "sim_time": sim.data.time,
            "ordinary_sensor_tag": cached_tag,
            "ordinary_lag_s": sim.data.time - cached_tag,
        }
        if refresh_every is not None and control_step % refresh_every == 0:
            observable = env._observables["agentview_image"]
            row["timer_before_force"] = observable._time_since_last_sample
            row["render_calls_before_force"] = sim.render_calls
            forced = env._get_observations(force_update=True)
            row["timer_after_force"] = observable._time_since_last_sample
            row["render_calls_added_by_force"] = sim.render_calls - row["render_calls_before_force"]
            row["forced_sensor_tag"] = float(forced["agentview_image"][0, 0, 0])
            row["clock_unchanged_by_force"] = sim.data.time == row["sim_time"]
            row["rgb_depth_tag_equal"] = all(
                np.all(forced[f"{camera}_depth"] == forced[f"{camera}_image"][0, 0, 0])
                for camera in ("agentview", "robot0_eye_in_hand")
            )
        events.append(row)
    return {
        "control_hz": rate,
        "model_timestep_s": timestep,
        "forced_refresh_every_control_steps": refresh_every,
        "min_ordinary_lag_s": min(row["ordinary_lag_s"] for row in events),
        "max_ordinary_lag_s": max(row["ordinary_lag_s"] for row in events),
        "events": events,
    }


def audit(root):
    paths, namespace, base, sensors, timestep = load_contract(Path(root))
    cases = [
        run_case(namespace, base, sensors, timestep, rate, interval)
        for rate in (10, 20, 40)
        for interval in (None, 1, 8)
    ]
    forced = [event for case in cases for event in case["events"] if "forced_sensor_tag" in event]
    if not all(
        event["clock_unchanged_by_force"]
        and event["rgb_depth_tag_equal"]
        and event["forced_sensor_tag"] == event["sim_time"]
        and event["render_calls_added_by_force"] == 2
        for event in forced
    ):
        raise ValueError("Unexpected pinned forced-refresh behavior")
    return {
        "scope": "Unchanged pinned AST functions with fake tagged CPU clock/render/controller",
        "source_pins": {
            key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for key, path in paths.items()
        },
        "cases": cases,
        "forced_events": len(forced),
        "real_renderer_or_runtime_sensor_ages_measured": False,
        "limitations": [
            "Synthetic tags are not RGB, metric depth or physical pose evidence.",
            "Source scheduling can explain differing samples but does not date0455frames.",
            "Actual runtime method overrides/timers/delays were not pinned in0455trace.",
            "Forced refresh advances observable timers without advancing this fake clock.",
        ],
    }


def saved_state_audit(root):
    root = Path(root)
    rows = [json.loads(line) for line in (root / "frame_coherence.jsonl").read_text().splitlines()][
        1:
    ]
    results = []
    for row in rows:
        arrays = verified_arrays(root, row)
        facts = row["runtime_facts"]
        for stream, camera in (("primary", "agentview"), ("wrist", "robot0_eye_in_hand")):
            index = facts["sim_camera_names"].index(camera)
            expected_pose = np.eye(4)
            expected_pose[:3, :3] = np.asarray(facts["sim_cam_xmat"][index]).reshape(3, 3) @ (
                np.diag([1.0, -1.0, -1.0])
            )
            expected_pose[:3, 3] = facts["sim_cam_xpos"][index]
            state_errors = {
                key: differences(arrays[f"model_raw_{key}"], arrays[f"geometry_{stream}_{key}"])
                for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
            }
            results.append(
                {
                    "query": row["query"],
                    "camera": stream,
                    "raw_robot_state_vs_fresh_observation": state_errors,
                    "calibration_vs_passive_sim_cv_pose": differences(
                        arrays[f"geometry_{stream}_world_from_camera"], expected_pose
                    ),
                }
            )
    return {
        "scope": "Saved0455 private state arrays and current passive sim camera pose only",
        "observations": results,
        "model_raw_sensor_pose_epoch_determined": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coherence-root", type=Path)
    args = parser.parse_args()
    result = audit(args.project_root)
    if args.coherence_root is not None:
        result["saved_state_audit"] = saved_state_audit(args.coherence_root)
    result["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "cases": len(result["cases"]),
                "forced_events": result["forced_events"],
                "real_renderer_or_runtime_sensor_ages_measured": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
