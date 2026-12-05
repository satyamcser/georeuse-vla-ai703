"""LIBERO camera-motion correspondence experiment.

The heavy LIBERO / robosuite imports stay inside the runner so this module can
still be imported by the core test environment.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from georeuse.adapters import LiberoCameraSpec, observation_from_libero_mapping
from georeuse.experiments.libero_smoke import (
    LiberoRenderSmokeConfig,
    _apply_render_environment,
    extract_camera_calibration,
    summarize_observation_mapping,
)
from georeuse.geometry import TokenCorrespondence, correspond_tokens
from georeuse.logging import MetricRecord, RunArtifactWriter
from georeuse.types import ObservationFrame, TokenGrid


@dataclass(frozen=True)
class LiberoCameraMotionCorrespondenceConfig:
    """Configuration for one non-training LIBERO camera-motion correspondence run."""

    suite: str = "libero_spatial"
    task_id: int = 0
    camera_name: str = "agentview"
    camera_height: int = 128
    camera_width: int = 128
    camera_depths: bool = True
    no_op_steps: int = 3
    action_dim: int = 7
    token_grid_rows: int = 16
    token_grid_cols: int = 16
    camera_shift_m: tuple[float, float, float] = (0.03, 0.0, 0.0)
    target_depth_tolerance_m: float = 0.03
    egl_vendor_json: str | None = None
    cuda_visible_devices: str | None = None
    mujoco_egl_device_id: str | None = None
    libero_config_path: str | None = None

    def __post_init__(self) -> None:
        if not self.suite:
            raise ValueError("suite must be non-empty")
        if self.task_id < 0:
            raise ValueError("task_id must be non-negative")
        if not self.camera_name:
            raise ValueError("camera_name must be non-empty")
        if self.camera_height <= 0 or self.camera_width <= 0:
            raise ValueError("camera dimensions must be positive")
        if self.no_op_steps < 0:
            raise ValueError("no_op_steps must be non-negative")
        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive")
        if self.token_grid_rows <= 0 or self.token_grid_cols <= 0:
            raise ValueError("token grid dimensions must be positive")
        if len(self.camera_shift_m) != 3:
            raise ValueError("camera_shift_m must contain three values")
        if self.target_depth_tolerance_m < 0.0:
            raise ValueError("target_depth_tolerance_m must be non-negative")


@dataclass(frozen=True)
class TokenCorrespondenceSummary:
    """Compact aggregate for a token correspondence field."""

    source_token_count: int
    valid_correspondences: int
    valid_correspondence_rate: float
    moved_token_count: int
    moved_token_rate: float
    same_token_count: int
    unique_target_token_count: int
    mean_pixel_displacement_px: float
    median_pixel_displacement_px: float
    max_pixel_displacement_px: float


@dataclass(frozen=True)
class LiberoCameraMotionCorrespondenceResult:
    """Result from one LIBERO camera-motion correspondence run."""

    config: LiberoCameraMotionCorrespondenceConfig
    benchmark: str
    task_id: int
    task_name: str
    language: str
    bddl_file: str
    init_states_count: int
    source_observation_summary: dict[str, object]
    target_observation_summary: dict[str, object]
    source_camera_calibration: dict[str, object]
    target_camera_calibration: dict[str, object]
    correspondence_summary: TokenCorrespondenceSummary
    saved_arrays: dict[str, str]
    run_dir: str | None = None


@dataclass(frozen=True)
class LiberoCameraMotionSweepConfig:
    """Configuration for a small non-training sweep over camera x translations."""

    suite: str = "libero_spatial"
    task_id: int = 0
    camera_name: str = "agentview"
    camera_height: int = 128
    camera_width: int = 128
    camera_depths: bool = True
    no_op_steps: int = 3
    action_dim: int = 7
    token_grid_rows: int = 16
    token_grid_cols: int = 16
    camera_shift_x_m: tuple[float, ...] = (0.0, 0.01, 0.03, 0.05)
    camera_shift_y_m: float = 0.0
    camera_shift_z_m: float = 0.0
    target_depth_tolerance_m: float = 0.03
    egl_vendor_json: str | None = None
    cuda_visible_devices: str | None = None
    mujoco_egl_device_id: str | None = None
    libero_config_path: str | None = None

    def __post_init__(self) -> None:
        if not self.camera_shift_x_m:
            raise ValueError("camera_shift_x_m must be non-empty")
        _ = LiberoCameraMotionCorrespondenceConfig(
            suite=self.suite,
            task_id=self.task_id,
            camera_name=self.camera_name,
            camera_height=self.camera_height,
            camera_width=self.camera_width,
            camera_depths=self.camera_depths,
            no_op_steps=self.no_op_steps,
            action_dim=self.action_dim,
            token_grid_rows=self.token_grid_rows,
            token_grid_cols=self.token_grid_cols,
            camera_shift_m=(
                self.camera_shift_x_m[0],
                self.camera_shift_y_m,
                self.camera_shift_z_m,
            ),
            target_depth_tolerance_m=self.target_depth_tolerance_m,
            egl_vendor_json=self.egl_vendor_json,
            cuda_visible_devices=self.cuda_visible_devices,
            mujoco_egl_device_id=self.mujoco_egl_device_id,
            libero_config_path=self.libero_config_path,
        )


@dataclass(frozen=True)
class LiberoCameraMotionSweepRow:
    """One correspondence row from a camera-motion sweep."""

    sweep_index: int
    camera_shift_m: tuple[float, float, float]
    source_token_count: int
    valid_correspondences: int
    valid_correspondence_rate: float
    same_token_count: int
    image_token_retention_rate: float
    image_token_false_miss_rate: float
    geometry_recoverable_moved_token_rate: float
    moved_token_count: int
    moved_token_rate: float
    unique_target_token_count: int
    mean_pixel_displacement_px: float
    median_pixel_displacement_px: float
    max_pixel_displacement_px: float


@dataclass(frozen=True)
class LiberoCameraMotionSweepResult:
    """Result from a small LIBERO camera-motion correspondence sweep."""

    config: LiberoCameraMotionSweepConfig
    row_count: int
    rows: list[LiberoCameraMotionSweepRow]
    run_dir: str | None = None


def run_libero_camera_motion_correspondence(
    config: LiberoCameraMotionCorrespondenceConfig,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
) -> LiberoCameraMotionCorrespondenceResult:
    """Capture two calibrated LIBERO views and compute token correspondence."""

    _apply_render_environment(
        LiberoRenderSmokeConfig(
            egl_vendor_json=config.egl_vendor_json,
            cuda_visible_devices=config.cuda_visible_devices,
            mujoco_egl_device_id=config.mujoco_egl_device_id,
            libero_config_path=config.libero_config_path,
        )
    )

    from libero.libero import benchmark  # type: ignore[import-not-found]
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
    from robosuite.utils.camera_utils import CameraMover  # type: ignore[import-not-found]

    benchmark_instance = benchmark.get_benchmark_dict()[config.suite]()
    task = benchmark_instance.get_task(config.task_id)
    bddl_file = benchmark_instance.get_task_bddl_file_path(config.task_id)
    init_states = benchmark_instance.get_task_init_states(config.task_id)

    env = None
    try:
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_names=[config.camera_name],
            camera_heights=config.camera_height,
            camera_widths=config.camera_width,
            camera_depths=config.camera_depths,
        )
        env.reset()
        env.set_init_state(init_states[0])
        for _ in range(config.no_op_steps):
            env.step([0.0] * config.action_dim)

        source_obs, source_calibration, source_frame = _capture_calibrated_frame(
            env,
            camera_name=config.camera_name,
            camera_height=config.camera_height,
            camera_width=config.camera_width,
            timestamp_s=float(config.no_op_steps),
        )

        mover = CameraMover(env.env, camera=config.camera_name)
        camera_pos, camera_quat = mover.get_camera_pose()
        moved_pos = np.asarray(camera_pos, dtype=np.float64) + np.asarray(
            config.camera_shift_m,
            dtype=np.float64,
        )
        mover.set_camera_pose(pos=moved_pos, quat=camera_quat)

        target_obs, target_calibration, target_frame = _capture_calibrated_frame(
            env,
            camera_name=config.camera_name,
            camera_height=config.camera_height,
            camera_width=config.camera_width,
            timestamp_s=float(config.no_op_steps),
        )
    finally:
        if env is not None:
            env.close()

    grid = TokenGrid(
        rows=config.token_grid_rows,
        cols=config.token_grid_cols,
        image_height=config.camera_height,
        image_width=config.camera_width,
    )
    correspondence = correspond_tokens(
        source_frame,
        target_frame,
        grid,
        grid,
        target_depth_tolerance_m=config.target_depth_tolerance_m,
    )
    correspondence_summary = summarize_token_correspondence(correspondence)

    result = LiberoCameraMotionCorrespondenceResult(
        config=config,
        benchmark=config.suite,
        task_id=config.task_id,
        task_name=task.name,
        language=task.language,
        bddl_file=bddl_file,
        init_states_count=len(init_states),
        source_observation_summary=summarize_observation_mapping(source_obs),
        target_observation_summary=summarize_observation_mapping(target_obs),
        source_camera_calibration=source_calibration,
        target_camera_calibration=target_calibration,
        correspondence_summary=correspondence_summary,
        saved_arrays={},
    )
    if run_root is None:
        return result

    writer = RunArtifactWriter(
        run_root=run_root,
        experiment="libero-camera-motion-correspondence",
        run_id=run_id,
        config=asdict(config),
        metadata={"runner": "georeuse.experiments.libero_correspondence"},
    )
    writer.start()
    saved_arrays = _write_frame_arrays(writer, source_obs, target_obs, config.camera_name)
    writer.write_artifact_json(
        "camera_calibration.json",
        {
            "source": source_calibration,
            "target": target_calibration,
        },
    )
    writer.write_artifact_json("correspondence.json", _correspondence_payload(correspondence))
    result = LiberoCameraMotionCorrespondenceResult(
        config=result.config,
        benchmark=result.benchmark,
        task_id=result.task_id,
        task_name=result.task_name,
        language=result.language,
        bddl_file=result.bddl_file,
        init_states_count=result.init_states_count,
        source_observation_summary=result.source_observation_summary,
        target_observation_summary=result.target_observation_summary,
        source_camera_calibration=result.source_camera_calibration,
        target_camera_calibration=result.target_camera_calibration,
        correspondence_summary=result.correspondence_summary,
        saved_arrays=saved_arrays,
        run_dir=str(writer.paths.root),
    )
    writer.write_artifact_json("summary.json", asdict(result))
    writer.append_metric(
        MetricRecord(
            step=0,
            name="valid_correspondence_rate",
            value=correspondence_summary.valid_correspondence_rate,
            split=config.camera_name,
        )
    )
    writer.append_metric(
        MetricRecord(
            step=0,
            name="moved_token_rate",
            value=correspondence_summary.moved_token_rate,
            split=config.camera_name,
        )
    )
    writer.append_metric(
        MetricRecord(
            step=0,
            name="mean_pixel_displacement_px",
            value=correspondence_summary.mean_pixel_displacement_px,
            split=config.camera_name,
        )
    )
    writer.finalize()
    return result


def run_libero_camera_motion_sweep(
    config: LiberoCameraMotionSweepConfig,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
) -> LiberoCameraMotionSweepResult:
    """Run a small sweep over camera x translations and log aggregate rows."""

    rows: list[LiberoCameraMotionSweepRow] = []
    for sweep_index, shift_x_m in enumerate(config.camera_shift_x_m):
        shift = (shift_x_m, config.camera_shift_y_m, config.camera_shift_z_m)
        correspondence_result = run_libero_camera_motion_correspondence(
            LiberoCameraMotionCorrespondenceConfig(
                suite=config.suite,
                task_id=config.task_id,
                camera_name=config.camera_name,
                camera_height=config.camera_height,
                camera_width=config.camera_width,
                camera_depths=config.camera_depths,
                no_op_steps=config.no_op_steps,
                action_dim=config.action_dim,
                token_grid_rows=config.token_grid_rows,
                token_grid_cols=config.token_grid_cols,
                camera_shift_m=shift,
                target_depth_tolerance_m=config.target_depth_tolerance_m,
                egl_vendor_json=config.egl_vendor_json,
                cuda_visible_devices=config.cuda_visible_devices,
                mujoco_egl_device_id=config.mujoco_egl_device_id,
                libero_config_path=config.libero_config_path,
            )
        )
        rows.append(
            sweep_row_from_summary(
                sweep_index=sweep_index,
                camera_shift_m=shift,
                summary=correspondence_result.correspondence_summary,
            )
        )

    result = LiberoCameraMotionSweepResult(config=config, row_count=len(rows), rows=rows)
    if run_root is None:
        return result

    writer = RunArtifactWriter(
        run_root=run_root,
        experiment="libero-camera-motion-sweep",
        run_id=run_id,
        config=asdict(config),
        metadata={"runner": "georeuse.experiments.libero_correspondence"},
    )
    writer.start()
    writer.write_artifact_json("rows.json", [asdict(row) for row in rows])
    writer.write_artifact_json("summary.json", asdict(result))
    for row in rows:
        split = f"x={row.camera_shift_m[0]:.4f}"
        writer.append_metric(
            MetricRecord(
                step=row.sweep_index,
                name="valid_correspondence_rate",
                value=row.valid_correspondence_rate,
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=row.sweep_index,
                name="moved_token_rate",
                value=row.moved_token_rate,
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=row.sweep_index,
                name="image_token_retention_rate",
                value=row.image_token_retention_rate,
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=row.sweep_index,
                name="image_token_false_miss_rate",
                value=row.image_token_false_miss_rate,
                split=split,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=row.sweep_index,
                name="mean_pixel_displacement_px",
                value=row.mean_pixel_displacement_px,
                split=split,
            )
        )
    writer.finalize()
    return LiberoCameraMotionSweepResult(
        config=result.config,
        row_count=result.row_count,
        rows=result.rows,
        run_dir=str(writer.paths.root),
    )


def summarize_token_correspondence(
    correspondence: TokenCorrespondence,
) -> TokenCorrespondenceSummary:
    """Aggregate token correspondence into movement and visibility metrics."""

    valid_mask = np.asarray(correspondence.valid_mask, dtype=np.bool_)
    valid_count = int(np.count_nonzero(valid_mask))
    source_count = int(correspondence.source_token_indices.shape[0])
    if valid_count == 0:
        return TokenCorrespondenceSummary(
            source_token_count=source_count,
            valid_correspondences=0,
            valid_correspondence_rate=0.0,
            moved_token_count=0,
            moved_token_rate=0.0,
            same_token_count=0,
            unique_target_token_count=0,
            mean_pixel_displacement_px=0.0,
            median_pixel_displacement_px=0.0,
            max_pixel_displacement_px=0.0,
        )

    valid_source_tokens = correspondence.source_token_indices[valid_mask]
    valid_target_tokens = correspondence.target_token_indices[valid_mask]
    moved_mask = valid_source_tokens != valid_target_tokens
    valid_source_pixels = correspondence.source_pixels[valid_mask]
    valid_target_pixels = correspondence.target_pixels[valid_mask]
    displacements = np.linalg.norm(valid_target_pixels - valid_source_pixels, axis=1)
    moved_count = int(np.count_nonzero(moved_mask))
    return TokenCorrespondenceSummary(
        source_token_count=source_count,
        valid_correspondences=valid_count,
        valid_correspondence_rate=valid_count / source_count if source_count else 0.0,
        moved_token_count=moved_count,
        moved_token_rate=moved_count / valid_count,
        same_token_count=valid_count - moved_count,
        unique_target_token_count=len(set(int(token) for token in valid_target_tokens)),
        mean_pixel_displacement_px=float(np.mean(displacements)),
        median_pixel_displacement_px=float(np.median(displacements)),
        max_pixel_displacement_px=float(np.max(displacements)),
    )


def sweep_row_from_summary(
    *,
    sweep_index: int,
    camera_shift_m: tuple[float, float, float],
    summary: TokenCorrespondenceSummary,
) -> LiberoCameraMotionSweepRow:
    """Convert one correspondence summary to a stable sweep row."""

    return LiberoCameraMotionSweepRow(
        sweep_index=sweep_index,
        camera_shift_m=camera_shift_m,
        source_token_count=summary.source_token_count,
        valid_correspondences=summary.valid_correspondences,
        valid_correspondence_rate=summary.valid_correspondence_rate,
        same_token_count=summary.same_token_count,
        image_token_retention_rate=(
            summary.same_token_count / summary.valid_correspondences
            if summary.valid_correspondences
            else 0.0
        ),
        image_token_false_miss_rate=summary.moved_token_rate,
        geometry_recoverable_moved_token_rate=(
            summary.moved_token_count / summary.source_token_count
            if summary.source_token_count
            else 0.0
        ),
        moved_token_count=summary.moved_token_count,
        moved_token_rate=summary.moved_token_rate,
        unique_target_token_count=summary.unique_target_token_count,
        mean_pixel_displacement_px=summary.mean_pixel_displacement_px,
        median_pixel_displacement_px=summary.median_pixel_displacement_px,
        max_pixel_displacement_px=summary.max_pixel_displacement_px,
    )


def _capture_calibrated_frame(
    env: Any,
    *,
    camera_name: str,
    camera_height: int,
    camera_width: int,
    timestamp_s: float,
) -> tuple[dict[str, object], dict[str, object], ObservationFrame]:
    captured = _capture_calibrated_frames(
        env,
        camera_names=(camera_name,),
        camera_height=camera_height,
        camera_width=camera_width,
        timestamp_s=timestamp_s,
    )
    return captured[camera_name]


def _capture_calibrated_frames(
    env: Any,
    *,
    camera_names: tuple[str, ...],
    camera_height: int,
    camera_width: int,
    timestamp_s: float,
    metric_depth_observer: Any = None,
) -> dict[str, tuple[dict[str, object], dict[str, object], ObservationFrame]]:
    if not camera_names:
        raise ValueError("camera_names must not be empty")
    observation = dict(env.env._get_observations(force_update=True))
    calibration = extract_camera_calibration(
        env,
        camera_names=camera_names,
        camera_height=camera_height,
        camera_width=camera_width,
    )
    captured = {}
    for camera_name in camera_names:
        depth_key = f"{camera_name}_depth"
        metric_depth = _metric_depth_from_normalized(
            env.sim,
            np.asarray(observation[depth_key]).squeeze(axis=-1),
        )
        if metric_depth_observer is not None:
            metric_depth_observer(env, camera_name, observation[depth_key], metric_depth)
        camera_observation = dict(observation)
        camera_observation[depth_key] = metric_depth
        camera_calibration = _require_camera_calibration(calibration, camera_name)
        merged = {
            f"{camera_name}_image": camera_observation[f"{camera_name}_image"],
            depth_key: camera_observation[depth_key],
            f"{camera_name}_intrinsics": camera_calibration["intrinsics"],
            f"{camera_name}_world_from_camera": camera_calibration["world_from_camera"],
        }
        frame = observation_from_libero_mapping(
            merged,
            LiberoCameraSpec(
                rgb_key=f"{camera_name}_image",
                depth_key=depth_key,
                intrinsics_key=f"{camera_name}_intrinsics",
                world_from_camera_key=f"{camera_name}_world_from_camera",
            ),
            timestamp_s=timestamp_s,
            metadata={"camera_name": camera_name, "depth_units": "meters"},
        )
        captured[camera_name] = (camera_observation, calibration, frame)
    return captured


def _metric_depth_from_normalized(sim: Any, normalized_depth: object) -> np.ndarray:
    """Pinned robosuite conversion, with temporaries confined to a private buffer."""

    depth = np.array(normalized_depth, dtype=np.float64, copy=True)
    assert np.all(depth >= 0.0) and np.all(depth <= 1.0)
    extent = sim.model.stat.extent
    far = sim.model.vis.map.zfar * extent
    near = sim.model.vis.map.znear * extent
    # Preserve the pinned operation order and never mutate borrowed sensor storage.
    np.multiply(depth, 1.0 - near / far, out=depth)
    np.subtract(1.0, depth, out=depth)
    np.divide(near, depth, out=depth)
    return depth


def _require_camera_calibration(
    calibration: Mapping[str, object],
    camera_name: str,
) -> Mapping[str, object]:
    value = calibration[camera_name]
    if not isinstance(value, Mapping):
        raise ValueError("camera calibration entry must be a mapping")
    return value


def _write_frame_arrays(
    writer: RunArtifactWriter,
    source_obs: Mapping[str, object],
    target_obs: Mapping[str, object],
    camera_name: str,
) -> dict[str, str]:
    saved: dict[str, str] = {}
    for prefix, observation in (("source", source_obs), ("target", target_obs)):
        for suffix in ("image", "depth"):
            key = f"{camera_name}_{suffix}"
            relative_path = f"{prefix}_{key}.npy"
            np.save(writer.artifact_path(relative_path), np.asarray(observation[key]))
            saved[f"{prefix}_{key}"] = relative_path
    return saved


def _correspondence_payload(correspondence: TokenCorrespondence) -> dict[str, object]:
    valid_indices = np.flatnonzero(correspondence.valid_mask)
    return {
        "source_token_indices": correspondence.source_token_indices.tolist(),
        "target_token_indices": correspondence.target_token_indices.tolist(),
        "valid_mask": correspondence.valid_mask.tolist(),
        "valid_source_token_indices": correspondence.source_token_indices[valid_indices].tolist(),
        "valid_target_token_indices": correspondence.target_token_indices[valid_indices].tolist(),
        "valid_source_pixels": correspondence.source_pixels[valid_indices].tolist(),
        "valid_target_pixels": correspondence.target_pixels[valid_indices].tolist(),
        "valid_world_points_m": correspondence.world_points_m[valid_indices].tolist(),
    }
