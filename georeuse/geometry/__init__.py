"""Camera geometry and world-correspondence primitives."""

from georeuse.geometry.projection import (
    ProjectionResult,
    TokenCorrespondence,
    backproject_depth_image,
    backproject_pixels,
    correspond_tokens,
    project_points,
    project_world_points,
    token_center_pixels,
    token_indices_for_pixels,
    valid_depth_mask,
    visibility_mask,
)

__all__ = [
    "ProjectionResult",
    "TokenCorrespondence",
    "backproject_depth_image",
    "backproject_pixels",
    "correspond_tokens",
    "project_points",
    "project_world_points",
    "token_center_pixels",
    "token_indices_for_pixels",
    "valid_depth_mask",
    "visibility_mask",
]
