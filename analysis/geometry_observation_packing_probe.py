"""Compare pinned observation packing with unused image copies removed."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import MethodType, SimpleNamespace

import numpy as np

from analysis.stage1_frame_coherence_report import verified_arrays
from analysis.stage1_observation_sampling_contract import load_contract

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts/remote/observation_sampling_sources_20261004"
FRAMES = ROOT / "artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528"
BASE_SHA = "16a044bf28cd39623c286d72f8be2f3789d53e215d77bef3b88ca33511c87687"
CAMERAS = ("agentview", "robot0_eye_in_hand")


def without_unused_image_copy(path, original):
    """Change only the archived append statement. Never patch loaded simulator code."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError("Archived robosuite base source does not match the pinned version")
    source = ast.parse(path.read_text())
    cls = next(item for item in source.body if isinstance(item, ast.ClassDef)
               and item.name == "MujocoEnv")
    function = next(item for item in cls.body if isinstance(item, ast.FunctionDef)
                    and item.name == original.__name__)
    expected = ast.dump(ast.parse("obs_by_modality[modality].append(np.array(array_obs))").body[0])
    changes = 0
    for parent in ast.walk(function):
        body = getattr(parent, "body", ())
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body):
            if ast.dump(stmt) == expected:
                guard = ast.parse(
                    "if (modality != 'image-state' or macros.CONCATENATE_IMAGES "
                    "or type(obs) is not np.ndarray or obs.dtype.kind not in 'bufi'): pass"
                ).body[0]
                guard.body = [stmt]
                body[i] = ast.copy_location(guard, stmt)
                changes += 1
    if changes != 1:
        raise ValueError("Expected one image packing statement")
    scope = original.__globals__.copy()
    tree = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), scope)
    return scope[original.__name__]


def load_frames():
    tag_rows = [
        json.loads(line) for line in (FRAMES / "frame_coherence.jsonl").read_text().splitlines()
    ][1:]
    frames = []
    for index, row in enumerate(tag_rows):
        if (row["episode"], row["query"], row["geometry_query"]) != (0, index, index):
            raise ValueError("Unexpected frame order")
        arrays = verified_arrays(FRAMES, row)
        frames.append({
            camera: (
                arrays[f"model_raw_{stream}_rgb"],
                arrays[f"model_raw_{stream}_normalized_depth"].squeeze(axis=-1),
            )
            for stream, camera in zip(("primary", "wrist"), CAMERAS, strict=True)
        })
    return frames


def make_environment(namespace, base, sensors, timestep, frames):
    env = SimpleNamespace(
        _observables=OrderedDict(), _obs_cache={}, model_timestep=timestep,
        index=0, rendered=[], sensor_calls=0,
    )

    def render(*, camera_name, **_):
        env.rendered.append((env.index, camera_name))
        return frames[env.index][camera_name]

    def proprioception(_):
        env.sensor_calls += 1
        return np.array([1.0, 2.0, float(env.index)])

    proprioception.__modality__ = "robot-state"
    env.sim = SimpleNamespace(render=render)
    env._update_observables = MethodType(base["_update_observables"], env)
    observable = namespace["Observable"]
    env._observables["proprio"] = observable("proprio", proprioception, sampling_rate=20)
    for camera in CAMERAS:
        functions, names = sensors["_create_camera_sensors"](env, camera, 256, 256, True, None)
        for name, function in zip(names, functions, strict=True):
            env._observables[name] = observable(name, function, sampling_rate=20)
    env.rendered.clear()
    env.sensor_calls = 0
    return env


def exact_arrays(left, right):
    if list(left) != list(right):
        raise ValueError("Observation keys or order changed")
    for key in left:
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise ValueError(f"Observation bytes changed at {key}")


def compare_state(left, right):
    if left.rendered != right.rendered or left.sensor_calls != right.sensor_calls:
        raise ValueError("Sensor order or call count changed")
    exact_arrays(left._obs_cache, right._obs_cache)
    for name, first in left._observables.items():
        second = right._observables[name]
        for key in ("_time_since_last_sample", "_current_delay", "_sampled"):
            if getattr(first, key) != getattr(second, key):
                raise ValueError(f"Sensor state changed at {name}.{key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(ROOT / "runs"):
        parser.error("Output must be under the project runs directory")
    paths, namespace, base, sensors, timestep = load_contract(ARCHIVE)
    eager = base["_get_observations"]
    candidate = without_unused_image_copy(paths["base"], eager)
    frames = load_frames()
    cases = {}
    for concat in (False, True):
        eager.__globals__["macros"].CONCATENATE_IMAGES = concat
        envs = [make_environment(namespace, base, sensors, timestep, frames) for _ in range(2)]
        for index in range(len(frames)):
            for env in envs:
                env.index = index
                if index == 5:
                    env._obs_cache = {}
                    for obs in env._observables.values():
                        obs.reset()
            for force in (True, False):
                outputs = [fn(env, force_update=force)
                           for fn, env in zip((eager, candidate), envs, strict=True)]
                exact_arrays(*outputs)
                compare_state(*envs)
        samples = [[], []]
        for block in range(41):
            for slot in ((0, 1) if block % 2 == 0 else (1, 0)):
                env, fn = envs[slot], (eager, candidate)[slot]
                start = perf_counter_ns()
                for index in range(len(frames)):
                    env.index = index
                    fn(env, force_update=True)
                if block >= 10:
                    samples[slot].append((perf_counter_ns() - start) / len(frames) / 1e6)
        cases[str(concat).lower()] = {
            "paired_observation_checks": 2 * len(frames),
            "eager_ms_per_query": samples[0],
            "candidate_ms_per_query": samples[1],
            "median_paired_delta_ms_per_query": median(
                new - old for old, new in zip(*samples, strict=True)
            ),
        }
    result = {
        "scope": "Pinned robosuite methods with archived camera bytes and a no-render CPU stub.",
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "cases_by_concatenate_images": cases,
    }
    with output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
