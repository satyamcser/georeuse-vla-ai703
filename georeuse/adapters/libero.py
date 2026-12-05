"""LIBERO / robosuite adapter helpers.

The helpers in this module intentionally avoid importing LIBERO at module import
time. That keeps core tests light and lets dedicated simulator environments own
the heavy robosuite / MuJoCo dependency stack.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from georeuse.adapters.simulator import SimulatorTaskSpec
from georeuse.types import CameraIntrinsics, FloatArray, ObservationFrame, SE3Transform, UInt8Array


@dataclass(frozen=True)
class LiberoCameraSpec:
    """Camera-key mapping for a LIBERO RGB-D observation."""

    rgb_key: str
    depth_key: str
    intrinsics_key: str
    world_from_camera_key: str


@dataclass(frozen=True)
class LiberoTaskSpec(SimulatorTaskSpec):
    """LIBERO task descriptor with benchmark file metadata."""

    bddl_file: str | None = None
    init_states_file: str | None = None


def libero_task_spec(
    *,
    suite: str,
    task_id: int,
    task_name: str,
    language_instruction: str,
    bddl_file: str | None = None,
    init_states_file: str | None = None,
) -> LiberoTaskSpec:
    return LiberoTaskSpec(
        benchmark="LIBERO",
        suite=suite,
        task_id=task_id,
        task_name=task_name,
        language_instruction=language_instruction,
        bddl_file=bddl_file,
        init_states_file=init_states_file,
    )


def observation_from_libero_mapping(
    observation: Mapping[str, object],
    camera: LiberoCameraSpec,
    *,
    timestamp_s: float,
    metadata: Mapping[str, str] | None = None,
) -> ObservationFrame:
    """Convert a LIBERO-style observation dictionary to `ObservationFrame`."""

    rgb = _as_rgb(observation[camera.rgb_key])
    depth = _as_depth(observation[camera.depth_key], rgb.shape[0], rgb.shape[1])
    intrinsics = _as_intrinsics(observation[camera.intrinsics_key], rgb.shape[1], rgb.shape[0])
    world_from_camera = _as_se3(observation[camera.world_from_camera_key])
    return ObservationFrame(
        rgb=rgb,
        depth_m=depth,
        intrinsics=intrinsics,
        world_from_camera=world_from_camera,
        timestamp_s=timestamp_s,
        metadata=metadata,
    )


def _as_rgb(value: object) -> UInt8Array:
    rgb = np.asarray(value)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("LIBERO rgb observation must have shape (H, W, 3)")
    if rgb.dtype == np.uint8:
        return rgb
    if np.issubdtype(rgb.dtype, np.floating):
        if np.nanmin(rgb) >= 0.0 and np.nanmax(rgb) <= 1.0:
            return np.asarray(np.rint(rgb * 255.0), dtype=np.uint8)
    raise ValueError("LIBERO rgb observation must be uint8 or float in [0, 1]")


def _as_depth(value: object, height: int, width: int) -> FloatArray:
    depth = np.asarray(value, dtype=np.float64)
    if depth.shape == (height, width, 1):
        depth = depth[:, :, 0]
    if depth.shape != (height, width):
        raise ValueError("LIBERO depth observation shape must match rgb height and width")
    if np.any(~np.isfinite(depth)):
        raise ValueError("LIBERO depth observation must be finite")
    if np.any(depth < 0.0):
        raise ValueError("LIBERO depth observation must be non-negative")
    return depth


def _as_intrinsics(value: object, width: int, height: int) -> CameraIntrinsics:
    if isinstance(value, CameraIntrinsics):
        return value
    if isinstance(value, Mapping):
        return CameraIntrinsics(
            width=width,
            height=height,
            fx=float(value["fx"]),
            fy=float(value["fy"]),
            cx=float(value["cx"]),
            cy=float(value["cy"]),
        )
    data = np.asarray(value, dtype=np.float64)
    if data.shape == (3, 3):
        return CameraIntrinsics(
            width=width,
            height=height,
            fx=float(data[0, 0]),
            fy=float(data[1, 1]),
            cx=float(data[0, 2]),
            cy=float(data[1, 2]),
        )
    raise ValueError("LIBERO intrinsics must be a 3x3 matrix, mapping, or CameraIntrinsics")


def _as_se3(value: object) -> SE3Transform:
    if isinstance(value, SE3Transform):
        return value
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("LIBERO world_from_camera must be an SE(3) 4x4 matrix")
    return SE3Transform(rotation=matrix[:3, :3], translation=matrix[:3, 3])
