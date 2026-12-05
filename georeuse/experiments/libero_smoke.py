"""LIBERO reset/render smoke runner.

This module imports LIBERO only inside the runner function so the core package
remains importable in lightweight development environments.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from georeuse.adapters import LiberoCameraSpec, observation_from_libero_mapping
from georeuse.logging import MetricRecord, RunArtifactWriter

DEFAULT_LIBERO_CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")


@dataclass(frozen=True)
class LiberoRenderSmokeConfig:
    """Configuration for a tiny non-training LIBERO environment smoke test."""

    suite: str = "libero_spatial"
    task_id: int = 0
    camera_names: tuple[str, ...] = DEFAULT_LIBERO_CAMERA_NAMES
    camera_height: int = 128
    camera_width: int = 128
    camera_depths: bool = True
    no_op_steps: int = 3
    action_dim: int = 7
    egl_vendor_json: str | None = None
    cuda_visible_devices: str | None = None
    mujoco_egl_device_id: str | None = None
    libero_config_path: str | None = None

    def __post_init__(self) -> None:
        if not self.suite:
            raise ValueError("suite must be non-empty")
        if self.task_id < 0:
            raise ValueError("task_id must be non-negative")
        if not self.camera_names:
            raise ValueError("camera_names must be non-empty")
        if any(not name for name in self.camera_names):
            raise ValueError("camera_names must contain non-empty names")
        if self.camera_height <= 0 or self.camera_width <= 0:
            raise ValueError("camera dimensions must be positive")
        if self.no_op_steps < 0:
            raise ValueError("no_op_steps must be non-negative")
        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive")


@dataclass(frozen=True)
class LiberoRenderSmokeResult:
    """Result from one LIBERO reset/render smoke run."""

    config: LiberoRenderSmokeConfig
    benchmark: str
    task_id: int
    task_name: str
    language: str
    bddl_file: str
    init_states_count: int
    reward: float
    done: bool
    observation_summary: dict[str, object]
    camera_calibration: dict[str, object]
    calibrated_observation_summary: dict[str, object]
    saved_arrays: dict[str, str]
    run_dir: str | None = None


def run_libero_render_smoke(
    config: LiberoRenderSmokeConfig,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
) -> LiberoRenderSmokeResult:
    """Instantiate one LIBERO task, reset it, step no-op actions, and summarize RGB-D output."""

    _apply_render_environment(config)

    from libero.libero import benchmark  # type: ignore[import-not-found]
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]

    benchmark_instance = benchmark.get_benchmark_dict()[config.suite]()
    task = benchmark_instance.get_task(config.task_id)
    bddl_file = benchmark_instance.get_task_bddl_file_path(config.task_id)
    init_states = benchmark_instance.get_task_init_states(config.task_id)

    env = None
    reward = 0.0
    done = False
    obs: dict[str, object] = {}
    try:
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_names=list(config.camera_names),
            camera_heights=config.camera_height,
            camera_widths=config.camera_width,
            camera_depths=config.camera_depths,
        )
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(config.no_op_steps):
            obs, reward, done, _info = env.step([0.0] * config.action_dim)
        camera_calibration = extract_camera_calibration(
            env,
            camera_names=config.camera_names,
            camera_height=config.camera_height,
            camera_width=config.camera_width,
        )
    finally:
        if env is not None:
            env.close()

    result = LiberoRenderSmokeResult(
        config=config,
        benchmark=config.suite,
        task_id=config.task_id,
        task_name=task.name,
        language=task.language,
        bddl_file=bddl_file,
        init_states_count=len(init_states),
        reward=float(reward),
        done=bool(done),
        observation_summary=summarize_observation_mapping(obs),
        camera_calibration=camera_calibration,
        calibrated_observation_summary=summarize_calibrated_observations(
            obs,
            camera_calibration,
            timestamp_s=float(config.no_op_steps),
        ),
        saved_arrays={},
    )
    if run_root is None:
        return result

    writer = RunArtifactWriter(
        run_root=run_root,
        experiment="libero-render-smoke",
        run_id=run_id,
        config=asdict(config),
        metadata={"runner": "georeuse.experiments.libero_smoke"},
    )
    writer.start()
    saved_arrays = _write_observation_arrays(writer, obs)
    result = LiberoRenderSmokeResult(
        config=result.config,
        benchmark=result.benchmark,
        task_id=result.task_id,
        task_name=result.task_name,
        language=result.language,
        bddl_file=result.bddl_file,
        init_states_count=result.init_states_count,
        reward=result.reward,
        done=result.done,
        observation_summary=result.observation_summary,
        camera_calibration=result.camera_calibration,
        calibrated_observation_summary=result.calibrated_observation_summary,
        saved_arrays=saved_arrays,
        run_dir=str(writer.paths.root),
    )
    writer.write_artifact_json("camera_calibration.json", camera_calibration)
    writer.write_artifact_json("summary.json", asdict(result))
    writer.append_metric(
        MetricRecord(
            step=0,
            name="observation_key_count",
            value=len(result.observation_summary),
            split=config.suite,
        )
    )
    writer.append_metric(
        MetricRecord(step=0, name="render_success", value=1.0, split=config.suite)
    )
    writer.finalize()
    return result


def extract_camera_calibration(
    env: Any,
    *,
    camera_names: tuple[str, ...],
    camera_height: int,
    camera_width: int,
) -> dict[str, object]:
    """Extract robosuite camera intrinsics and world-frame camera poses."""

    from robosuite.utils.camera_utils import (  # type: ignore[import-not-found]
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
        get_camera_transform_matrix,
    )

    calibration: dict[str, object] = {}
    sim = env.sim
    for camera_name in camera_names:
        intrinsics = np.asarray(
            get_camera_intrinsic_matrix(
                sim=sim,
                camera_name=camera_name,
                camera_height=camera_height,
                camera_width=camera_width,
            ),
            dtype=np.float64,
        )
        world_from_camera = np.asarray(
            get_camera_extrinsic_matrix(sim=sim, camera_name=camera_name),
            dtype=np.float64,
        )
        world_to_pixel = np.asarray(
            get_camera_transform_matrix(
                sim=sim,
                camera_name=camera_name,
                camera_height=camera_height,
                camera_width=camera_width,
            ),
            dtype=np.float64,
        )
        calibration[camera_name] = {
            "intrinsics": intrinsics.tolist(),
            "world_from_camera": world_from_camera.tolist(),
            "world_to_pixel": world_to_pixel.tolist(),
        }
    return calibration


def summarize_calibrated_observations(
    observation: Mapping[str, object],
    camera_calibration: Mapping[str, object],
    *,
    timestamp_s: float,
) -> dict[str, object]:
    """Validate and summarize calibrated RGB-D observations for configured cameras."""

    summary: dict[str, object] = {}
    for camera_name, calibration in sorted(camera_calibration.items()):
        if not isinstance(calibration, dict):
            raise ValueError("camera calibration entries must be mappings")
        rgb_key = f"{camera_name}_image"
        depth_key = f"{camera_name}_depth"
        if rgb_key not in observation or depth_key not in observation:
            continue
        merged = {
            rgb_key: observation[rgb_key],
            depth_key: observation[depth_key],
            f"{camera_name}_intrinsics": calibration["intrinsics"],
            f"{camera_name}_world_from_camera": calibration["world_from_camera"],
        }
        frame = observation_from_libero_mapping(
            merged,
            LiberoCameraSpec(
                rgb_key=rgb_key,
                depth_key=depth_key,
                intrinsics_key=f"{camera_name}_intrinsics",
                world_from_camera_key=f"{camera_name}_world_from_camera",
            ),
            timestamp_s=timestamp_s,
            metadata={"camera_name": camera_name},
        )
        summary[camera_name] = {
            "rgb_shape": list(frame.rgb.shape),
            "depth_shape": None if frame.depth_m is None else list(frame.depth_m.shape),
            "fx": frame.intrinsics.fx,
            "fy": frame.intrinsics.fy,
            "cx": frame.intrinsics.cx,
            "cy": frame.intrinsics.cy,
            "world_from_camera_translation": frame.world_from_camera.translation.tolist(),
        }
    return summary


def summarize_observation_mapping(observation: dict[str, object]) -> dict[str, object]:
    """Summarize a LIBERO observation dictionary without storing bulky state in JSON."""

    summary: dict[str, object] = {}
    for key, value in sorted(observation.items()):
        if hasattr(value, "shape"):
            array = np.asarray(value)
            entry: dict[str, object] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            }
            if array.size and np.issubdtype(array.dtype, np.number):
                entry["min"] = float(np.nanmin(array))
                entry["max"] = float(np.nanmax(array))
                entry["mean"] = float(np.nanmean(array))
            summary[key] = entry
        else:
            summary[key] = {"type": type(value).__name__}
    return summary


def _apply_render_environment(config: LiberoRenderSmokeConfig) -> None:
    if config.egl_vendor_json is not None:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = config.egl_vendor_json
    if config.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = config.cuda_visible_devices
    if config.mujoco_egl_device_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = config.mujoco_egl_device_id
    if config.libero_config_path is not None:
        os.environ["LIBERO_CONFIG_PATH"] = config.libero_config_path
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def _write_observation_arrays(
    writer: RunArtifactWriter,
    observation: dict[str, object],
) -> dict[str, str]:
    saved: dict[str, str] = {}
    for key, value in sorted(observation.items()):
        if not (key.endswith("_image") or key.endswith("_depth")):
            continue
        array = np.asarray(value)
        relative_path = f"{key}.npy"
        np.save(writer.artifact_path(relative_path), array)
        saved[key] = relative_path
    return saved
