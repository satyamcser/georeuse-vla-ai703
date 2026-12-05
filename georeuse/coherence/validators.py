"""Physical cache-coherence validators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from georeuse.geometry import project_world_points
from georeuse.types import CacheEntry, CoherenceStatus, FloatArray, ObservationFrame


@dataclass(frozen=True)
class DepthCoherenceConfig:
    """Depth and age thresholds for physical cache-coherence checks."""

    depth_tolerance_m: float = 0.02
    max_age_steps: int | None = None

    def __post_init__(self) -> None:
        if self.depth_tolerance_m < 0.0:
            raise ValueError("depth_tolerance_m must be non-negative")
        if self.max_age_steps is not None and self.max_age_steps < 0:
            raise ValueError("max_age_steps must be non-negative when provided")


@dataclass(frozen=True)
class CoherenceDecision:
    """Result of validating one cached neural state against the current scene."""

    coherent: bool
    status: CoherenceStatus
    reason: str
    expected_depth_m: float | None = None
    observed_depth_m: float | None = None
    pixel_xy: tuple[float, float] | None = None


def validate_entry_coherence(
    entry: CacheEntry,
    observation: ObservationFrame,
    *,
    current_step: int,
    config: DepthCoherenceConfig | None = None,
) -> CoherenceDecision:
    """Validate whether a cached entry still matches the current physical scene."""

    if current_step < 0:
        raise ValueError("current_step must be non-negative")
    cfg = config or DepthCoherenceConfig()
    if entry.coherence is not CoherenceStatus.VALID:
        return CoherenceDecision(
            coherent=False,
            status=entry.coherence,
            reason=f"entry already marked {entry.coherence.value}",
        )
    if cfg.max_age_steps is not None and current_step - entry.created_step > cfg.max_age_steps:
        return CoherenceDecision(
            coherent=False,
            status=CoherenceStatus.STALE,
            reason="entry exceeded max_age_steps",
        )
    if observation.depth_m is None:
        return CoherenceDecision(
            coherent=False,
            status=CoherenceStatus.UNKNOWN,
            reason="observation has no depth",
        )

    projection = project_world_points(
        entry.world_centroid_m.reshape(1, 3),
        observation.world_from_camera,
        observation.intrinsics,
    )
    expected_depth = float(projection.depth_m[0])
    pixel = projection.pixels[0]
    if not bool(projection.in_bounds[0]):
        return CoherenceDecision(
            coherent=False,
            status=CoherenceStatus.OCCLUDED,
            reason="entry projects outside current view",
            expected_depth_m=expected_depth,
            pixel_xy=_pixel_tuple(pixel),
        )

    x = int(np.rint(pixel[0]))
    y = int(np.rint(pixel[1]))
    if x < 0 or x >= observation.intrinsics.width or y < 0 or y >= observation.intrinsics.height:
        return CoherenceDecision(
            coherent=False,
            status=CoherenceStatus.OCCLUDED,
            reason="rounded projection falls outside current depth image",
            expected_depth_m=expected_depth,
            pixel_xy=_pixel_tuple(pixel),
        )

    observed_depth = float(observation.depth_m[y, x])
    if not np.isfinite(observed_depth) or observed_depth <= 0.0:
        return CoherenceDecision(
            coherent=False,
            status=CoherenceStatus.UNKNOWN,
            reason="current depth is invalid at projected location",
            expected_depth_m=expected_depth,
            observed_depth_m=None,
            pixel_xy=_pixel_tuple(pixel),
        )

    delta = observed_depth - expected_depth
    if abs(delta) <= cfg.depth_tolerance_m:
        return CoherenceDecision(
            coherent=True,
            status=CoherenceStatus.VALID,
            reason="depth matches cached physical point",
            expected_depth_m=expected_depth,
            observed_depth_m=observed_depth,
            pixel_xy=_pixel_tuple(pixel),
        )
    if delta < -cfg.depth_tolerance_m:
        return CoherenceDecision(
            coherent=False,
            status=CoherenceStatus.OCCLUDED,
            reason="nearer surface occludes cached physical point",
            expected_depth_m=expected_depth,
            observed_depth_m=observed_depth,
            pixel_xy=_pixel_tuple(pixel),
        )
    return CoherenceDecision(
        coherent=False,
        status=CoherenceStatus.MOVED,
        reason="cached physical point no longer matches observed depth",
        expected_depth_m=expected_depth,
        observed_depth_m=observed_depth,
        pixel_xy=_pixel_tuple(pixel),
    )


def _pixel_tuple(pixel: FloatArray) -> tuple[float, float]:
    return (float(pixel[0]), float(pixel[1]))
