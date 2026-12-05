"""Shared typed contracts for GeoReuse-VLA.

These contracts are intentionally model-agnostic. They describe the geometry,
token layout, and cache bookkeeping surfaces that OpenVLA-OFT, OpenPI, GR00T,
and simulator adapters can share without depending on one another.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    FloatArray = NDArray[np.float64]
    AnyFloatArray = NDArray[Any]
    UInt8Array = NDArray[np.uint8]
else:
    FloatArray = np.ndarray
    AnyFloatArray = np.ndarray
    UInt8Array = np.ndarray


def _require_finite(name: str, value: AnyFloatArray) -> None:
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain only finite values")


_SE3_IDENTITY = np.eye(3, dtype=np.float64)
_SE3_ORTHOGONALITY_TOLERANCE = 1e-5 + 1e-5 * np.abs(_SE3_IDENTITY)
_SE3_IDENTITY.setflags(write=False)
_SE3_ORTHOGONALITY_TOLERANCE.setflags(write=False)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics for one calibrated RGB-D camera stream."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera image dimensions must be positive")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("camera focal lengths must be positive")

    @property
    def matrix(self) -> FloatArray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SE3Transform:
    """Rigid transform represented as target-frame-from-source-frame."""

    rotation: FloatArray
    translation: FloatArray

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=np.float64)
        translation = np.asarray(self.translation, dtype=np.float64)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)
        if rotation.shape != (3, 3):
            raise ValueError("rotation must have shape (3, 3)")
        if translation.shape != (3,):
            raise ValueError("translation must have shape (3,)")
        _require_finite("rotation", rotation)
        _require_finite("translation", translation)
        # Same finite-reference isclose formula, with the existing atol and rtol.
        if not np.all(
            np.abs(rotation.T @ rotation - _SE3_IDENTITY) <= _SE3_ORTHOGONALITY_TOLERANCE
        ):
            raise ValueError("rotation must be orthonormal")
        if not abs(np.linalg.det(rotation) - 1.0) <= 1e-5 + 1e-5:
            raise ValueError("rotation determinant must be 1")

    @classmethod
    def identity(cls) -> SE3Transform:
        return cls(rotation=np.eye(3, dtype=np.float64), translation=np.zeros(3, dtype=np.float64))

    @property
    def matrix(self) -> FloatArray:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation
        transform[:3, 3] = self.translation
        return transform

    def inverse(self) -> SE3Transform:
        inverse_rotation = self.rotation.T
        return SE3Transform(
            rotation=inverse_rotation,
            translation=-(inverse_rotation @ self.translation),
        )

    def transform_points(self, points: FloatArray) -> FloatArray:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        _require_finite("points", points)
        return np.asarray(points @ self.rotation.T + self.translation, dtype=np.float64)


@dataclass(frozen=True)
class TokenGrid:
    """Mapping between image pixels and visual token positions."""

    rows: int
    cols: int
    image_height: int
    image_width: int

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.image_height, self.image_width) <= 0:
            raise ValueError("token grid and image dimensions must be positive")

    @property
    def token_count(self) -> int:
        return self.rows * self.cols

    def center_pixel(self, row: int, col: int) -> tuple[float, float]:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError("token index is outside the grid")
        x = (col + 0.5) * self.image_width / self.cols
        y = (row + 0.5) * self.image_height / self.rows
        return (x, y)


@dataclass(frozen=True)
class ObservationFrame:
    """One calibrated policy observation before model-specific preprocessing."""

    rgb: UInt8Array
    depth_m: FloatArray | None
    intrinsics: CameraIntrinsics
    world_from_camera: SE3Transform
    timestamp_s: float
    metadata: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        rgb = np.asarray(self.rgb)
        if rgb.shape != (self.intrinsics.height, self.intrinsics.width, 3):
            raise ValueError("rgb shape must be (height, width, 3) from intrinsics")
        if rgb.dtype != np.uint8:
            raise ValueError("rgb must use uint8 storage")
        if self.depth_m is not None:
            depth = np.asarray(self.depth_m, dtype=np.float64)
            object.__setattr__(self, "depth_m", depth)
            if depth.shape != (self.intrinsics.height, self.intrinsics.width):
                raise ValueError("depth_m shape must be (height, width) from intrinsics")
            _require_finite("depth_m", depth)
        if not np.isfinite(self.timestamp_s):
            raise ValueError("timestamp_s must be finite")


@dataclass(frozen=True)
class CacheAddress:
    """Geometry-addressed neural-state key for one layer and region."""

    layer: int
    voxel: tuple[int, int, int]
    token_index: int | None = None

    def __post_init__(self) -> None:
        if self.layer < 0:
            raise ValueError("layer must be non-negative")
        if len(self.voxel) != 3:
            raise ValueError("voxel must contain three integer coordinates")
        if self.token_index is not None and self.token_index < 0:
            raise ValueError("token_index must be non-negative when provided")


class CoherenceStatus(str, Enum):
    """Physical validity state of a cached neural state."""

    VALID = "valid"
    OCCLUDED = "occluded"
    MOVED = "moved"
    STALE = "stale"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CacheEntry:
    """Stored neural state plus the physical evidence used to reuse it."""

    address: CacheAddress
    state: FloatArray
    world_centroid_m: FloatArray
    created_step: int
    coherence: CoherenceStatus = CoherenceStatus.UNKNOWN

    def __post_init__(self) -> None:
        state = np.asarray(self.state)
        centroid = np.asarray(self.world_centroid_m, dtype=np.float64)
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "world_centroid_m", centroid)
        if state.size == 0:
            raise ValueError("state must not be empty")
        if centroid.shape != (3,):
            raise ValueError("world_centroid_m must have shape (3,)")
        _require_finite("world_centroid_m", centroid)
        if self.created_step < 0:
            raise ValueError("created_step must be non-negative")


@dataclass(frozen=True)
class ReuseDecision:
    """Decision emitted by the reuse policy before model execution."""

    reuse: bool
    address: CacheAddress
    reason: str
    score: float | None = None

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("reason must be non-empty")
        if self.score is not None and not np.isfinite(self.score):
            raise ValueError("score must be finite when provided")
