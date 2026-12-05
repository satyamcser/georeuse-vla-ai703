"""Camera geometry and world-correspondence primitives."""

from georeuse.geometry.projection import (
    ProjectionResult,
    TokenCorrespondence,
    backproject_depth_image,
    camera_is_static,
    backproject_pixels,
    correspond_tokens,
    correspond_tokens_static_camera,
    project_points,
    project_world_points,
    static_camera_grid_supported,
    token_center_pixels,
    token_indices_for_pixels,
    valid_depth_mask,
    visibility_mask,
)

__all__ = [
    "ProjectionResult",
    "TokenCorrespondence",
    "backproject_depth_image",
    "camera_is_static",
    "backproject_pixels",
    "correspond_tokens",
    "correspond_tokens_static_camera",
    "project_points",
    "project_world_points",
    "static_camera_grid_supported",
    "token_center_pixels",
    "token_indices_for_pixels",
    "valid_depth_mask",
    "visibility_mask",
]
