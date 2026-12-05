"""Projection, backprojection, visibility, and token correspondence."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from georeuse.types import CameraIntrinsics, FloatArray, ObservationFrame, SE3Transform, TokenGrid

BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ProjectionResult:
    """Camera projection result for a batch of 3D points."""

    pixels: FloatArray
    depth_m: FloatArray
    in_bounds: BoolArray


@dataclass(frozen=True)
class TokenCorrespondence:
    """Token-level physical correspondence between two calibrated observations."""

    source_token_indices: IntArray
    target_token_indices: IntArray
    source_pixels: FloatArray
    target_pixels: FloatArray
    world_points_m: FloatArray
    valid_mask: BoolArray


def valid_depth_mask(
    depth_m: FloatArray,
    *,
    min_depth_m: float = 1e-6,
    max_depth_m: float | None = None,
) -> BoolArray:
    """Return finite positive depth pixels within the configured metric range."""

    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth_m must have shape (H, W)")
    mask = np.isfinite(depth) & (depth > min_depth_m)
    if max_depth_m is not None:
        if max_depth_m <= min_depth_m:
            raise ValueError("max_depth_m must be larger than min_depth_m")
        mask &= depth <= max_depth_m
    return np.asarray(mask, dtype=np.bool_)


def backproject_pixels(
    pixels: FloatArray,
    depth_m: FloatArray,
    intrinsics: CameraIntrinsics,
) -> FloatArray:
    """Backproject pixel coordinates and depths into camera-frame 3D points."""

    pixel_array = np.asarray(pixels, dtype=np.float64)
    depth = np.asarray(depth_m, dtype=np.float64)
    if pixel_array.ndim != 2 or pixel_array.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2)")
    if depth.ndim != 1 or depth.shape[0] != pixel_array.shape[0]:
        raise ValueError("depth_m must have shape (N,)")
    if not np.all(np.isfinite(pixel_array)) or not np.all(np.isfinite(depth)):
        raise ValueError("pixels and depth_m must be finite")
    if np.any(depth <= 0.0):
        raise ValueError("depth_m must be positive")

    x = (pixel_array[:, 0] - intrinsics.cx) * depth / intrinsics.fx
    y = (pixel_array[:, 1] - intrinsics.cy) * depth / intrinsics.fy
    return np.asarray(np.stack([x, y, depth], axis=1), dtype=np.float64)


def backproject_depth_image(
    depth_m: FloatArray,
    intrinsics: CameraIntrinsics,
    *,
    mask: BoolArray | None = None,
    world_from_camera: SE3Transform | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Backproject a depth image to camera or world points.

    Returns `(points, pixels)`, both filtered by the supplied mask or valid depth.
    """

    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("depth_m shape must match intrinsics")
    valid = valid_depth_mask(depth) if mask is None else np.asarray(mask, dtype=np.bool_)
    if valid.shape != depth.shape:
        raise ValueError("mask shape must match depth_m")

    ys, xs = np.nonzero(valid)
    pixels = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    points = backproject_pixels(pixels, depth[ys, xs], intrinsics)
    if world_from_camera is not None:
        points = world_from_camera.transform_points(points)
    return points, pixels.astype(np.float64)


def project_points(points_camera_m: FloatArray, intrinsics: CameraIntrinsics) -> ProjectionResult:
    """Project camera-frame 3D points into image pixels."""

    points = np.asarray(points_camera_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_camera_m must have shape (N, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("points_camera_m must be finite")

    z = points[:, 2]
    pixels = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    in_front = z > 0.0
    pixels[in_front, 0] = intrinsics.fx * points[in_front, 0] / z[in_front] + intrinsics.cx
    pixels[in_front, 1] = intrinsics.fy * points[in_front, 1] / z[in_front] + intrinsics.cy
    in_bounds = (
        in_front
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < intrinsics.width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < intrinsics.height)
    )
    return ProjectionResult(pixels=pixels, depth_m=z.astype(np.float64), in_bounds=in_bounds)


def project_world_points(
    points_world_m: FloatArray,
    world_from_camera: SE3Transform,
    intrinsics: CameraIntrinsics,
) -> ProjectionResult:
    """Project world-frame points into a camera described by `world_from_camera`."""

    camera_points = _world_to_camera_points(np.asarray(points_world_m), world_from_camera)
    return project_points(camera_points, intrinsics)


def visibility_mask(
    points_camera_m: FloatArray,
    intrinsics: CameraIntrinsics,
    *,
    depth_m: FloatArray | None = None,
    tolerance_m: float = 0.02,
) -> BoolArray:
    """Return points that project in-frame and are not occluded by a depth image."""

    if tolerance_m < 0.0:
        raise ValueError("tolerance_m must be non-negative")
    projection = project_points(points_camera_m, intrinsics)
    visible = projection.in_bounds.copy()
    if depth_m is None:
        return visible

    return _visibility_mask_from_projection(
        projection,
        intrinsics,
        depth_m=depth_m,
        tolerance_m=tolerance_m,
    )


def _visibility_mask_from_projection(
    projection: ProjectionResult,
    intrinsics: CameraIntrinsics,
    *,
    depth_m: FloatArray,
    tolerance_m: float,
) -> BoolArray:
    if tolerance_m < 0.0:
        raise ValueError("tolerance_m must be non-negative")
    visible = projection.in_bounds.copy()
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("depth_m shape must match intrinsics")

    indices = np.flatnonzero(visible)
    xs = np.rint(projection.pixels[indices, 0]).astype(np.int64)
    ys = np.rint(projection.pixels[indices, 1]).astype(np.int64)
    in_depth_bounds = (xs >= 0) & (xs < intrinsics.width) & (ys >= 0) & (ys < intrinsics.height)
    occlusion_ok = np.zeros(indices.shape[0], dtype=np.bool_)
    checked = indices[in_depth_bounds]
    checked_xs = xs[in_depth_bounds]
    checked_ys = ys[in_depth_bounds]
    observed_depth = depth[checked_ys, checked_xs]
    occlusion_ok[in_depth_bounds] = (
        np.isfinite(observed_depth)
        & (observed_depth > 0.0)
        & (projection.depth_m[checked] <= observed_depth + tolerance_m)
    )
    visible[indices] = occlusion_ok
    return visible


def token_indices_for_pixels(pixels: FloatArray, grid: TokenGrid) -> IntArray:
    """Map image pixels to flattened token indices, using `-1` for out-of-bounds."""

    pixel_array = np.asarray(pixels, dtype=np.float64)
    if pixel_array.ndim != 2 or pixel_array.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2)")

    in_bounds = (
        np.isfinite(pixel_array[:, 0])
        & np.isfinite(pixel_array[:, 1])
        & (pixel_array[:, 0] >= 0.0)
        & (pixel_array[:, 0] < grid.image_width)
        & (pixel_array[:, 1] >= 0.0)
        & (pixel_array[:, 1] < grid.image_height)
    )
    rows = np.zeros(pixel_array.shape[0], dtype=np.int64)
    cols = np.zeros(pixel_array.shape[0], dtype=np.int64)
    cols[in_bounds] = np.floor(
        pixel_array[in_bounds, 0] * grid.cols / grid.image_width
    ).astype(np.int64)
    rows[in_bounds] = np.floor(
        pixel_array[in_bounds, 1] * grid.rows / grid.image_height
    ).astype(np.int64)
    token_indices = np.full(pixel_array.shape[0], -1, dtype=np.int64)
    token_indices[in_bounds] = rows[in_bounds] * grid.cols + cols[in_bounds]
    return np.asarray(token_indices, dtype=np.int64)


def token_center_pixels(grid: TokenGrid) -> FloatArray:
    """Return center pixels for every token in flattened row-major order."""

    return _cached_token_center_pixels(
        grid.rows,
        grid.cols,
        grid.image_height,
        grid.image_width,
    ).copy()


@lru_cache(maxsize=64)
def _cached_token_center_pixels(
    rows: int,
    cols: int,
    image_height: int,
    image_width: int,
) -> FloatArray:
    col_centers = (np.arange(cols, dtype=np.float64) + 0.5) * image_width / cols
    row_centers = (np.arange(rows, dtype=np.float64) + 0.5) * image_height / rows
    xs, ys = np.meshgrid(col_centers, row_centers)
    centers = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1).astype(np.float64)
    centers.setflags(write=False)
    return centers


def _world_to_camera_points(
    points_world_m: FloatArray,
    world_from_camera: SE3Transform,
) -> FloatArray:
    points = np.asarray(points_world_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_world_m must have shape (N, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("points_world_m must be finite")
    return np.asarray(
        (points - world_from_camera.translation) @ world_from_camera.rotation,
        dtype=np.float64,
    )


def camera_is_static(
    source: ObservationFrame,
    target: ObservationFrame,
    *,
    atol: float = 1e-6,
) -> bool:
    """Return True when two frames share intrinsics and camera pose.

    Intrinsics must be equal (same image size and the same focal/principal
    values within `atol`). Rotation and translation of `world_from_camera` must
    match elementwise within `atol`. `atol=0.0` requires bitwise-equal values.
    """

    if atol < 0.0:
        raise ValueError("atol must be non-negative")
    left, right = source.intrinsics, target.intrinsics
    if (left.width, left.height) != (right.width, right.height):
        return False
    source_pose, target_pose = source.world_from_camera, target.world_from_camera
    # Fast path: bitwise-equal finite values (the fixed LIBERO agentview case).
    if (
        (left.fx, left.fy, left.cx, left.cy) == (right.fx, right.fy, right.cx, right.cy)
        and source_pose.rotation.tobytes() == target_pose.rotation.tobytes()
        and source_pose.translation.tobytes() == target_pose.translation.tobytes()
        and np.isfinite(source_pose.rotation).all()
        and np.isfinite(source_pose.translation).all()
        and all(np.isfinite((left.fx, left.fy, left.cx, left.cy)))
    ):
        return True
    left_values = np.array([left.fx, left.fy, left.cx, left.cy], dtype=np.float64)
    right_values = np.array([right.fx, right.fy, right.cx, right.cy], dtype=np.float64)
    pairs = (
        (left_values, right_values),
        (source_pose.rotation, target_pose.rotation),
        (source_pose.translation, target_pose.translation),
    )
    for a, b in pairs:
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return False
        if atol == 0.0:
            if not np.array_equal(a, b):
                return False
        elif not np.allclose(a, b, rtol=0.0, atol=atol):
            return False
    return True


def static_camera_grid_supported(grid: TokenGrid) -> bool:
    """True when every token centre is an integer pixel, so rounding cannot flip."""

    return grid.image_width % (2 * grid.cols) == 0 and grid.image_height % (2 * grid.rows) == 0


def correspond_tokens_static_camera(
    source: ObservationFrame,
    target: ObservationFrame,
    source_grid: TokenGrid,
    target_grid: TokenGrid,
    *,
    target_depth_tolerance_m: float = 0.02,
) -> TokenCorrespondence:
    """Correspondence for a camera that did not move between two frames.

    With unchanged intrinsics and pose every valid token centre maps to itself,
    so this skips the world round trip (camera -> world -> camera) and the
    reprojection. It keeps the same validity rules as `correspond_tokens`:
    the source depth must be valid and the current depth at that pixel must
    not occlude the source point by more than `target_depth_tolerance_m`.
    Moving objects in a static camera therefore still fail the depth check.

    What is skipped: pixel reprojection and token re-indexing. What is kept:
    the world points (identical bytes) and the camera-frame depth after the
    world round trip, so the occlusion test sees exactly the value eager sees
    (a 1-ULP depth difference flips tokens at the tolerance boundary).
    `target_pixels` equal the source token centres exactly, where eager carries
    ~1e-13 px of round-trip error; this only reaches the displacement metrics.

    Exact equivalence with eager requires bitwise-equal intrinsics/pose and
    integer-pixel token centres (`static_camera_grid_supported`). Callers must
    check `camera_is_static` first; this function does not re-verify the pose.
    """

    if source.depth_m is None:
        raise ValueError("source observation requires depth_m for geometric correspondence")
    if target.depth_m is None:
        raise ValueError("target observation requires depth_m for static-camera correspondence")
    if (source_grid.rows, source_grid.cols, source_grid.image_height, source_grid.image_width) != (
        target_grid.rows, target_grid.cols, target_grid.image_height, target_grid.image_width
    ):
        raise ValueError("static-camera correspondence requires identical token grids")
    if (
        source_grid.image_height != source.intrinsics.height
        or source_grid.image_width != source.intrinsics.width
    ):
        raise ValueError("source grid dimensions must match source intrinsics")
    if (
        target_grid.image_height != target.intrinsics.height
        or target_grid.image_width != target.intrinsics.width
    ):
        raise ValueError("target grid dimensions must match target intrinsics")
    if target_depth_tolerance_m < 0.0:
        raise ValueError("tolerance_m must be non-negative")

    count = source_grid.token_count
    source_pixels = token_center_pixels(source_grid)
    xs = np.clip(np.rint(source_pixels[:, 0]).astype(np.int64), 0, source.intrinsics.width - 1)
    ys = np.clip(np.rint(source_pixels[:, 1]).astype(np.int64), 0, source.intrinsics.height - 1)
    source_depth = source.depth_m[ys, xs]
    source_valid = valid_depth_mask(source_depth.reshape(-1, 1)).reshape(-1)

    world_points = np.full((count, 3), np.nan, dtype=np.float64)
    world_points[source_valid] = source.world_from_camera.transform_points(
        backproject_pixels(
            source_pixels[source_valid], source_depth[source_valid], source.intrinsics
        )
    )
    target_pixels = np.full((count, 2), np.nan, dtype=np.float64)
    target_pixels[source_valid] = source_pixels[source_valid]
    target_indices = np.full(count, -1, dtype=np.int64)
    target_indices[source_valid] = token_indices_for_pixels(
        source_pixels[source_valid], target_grid
    )

    roundtrip_depth = np.full(count, np.nan, dtype=np.float64)
    roundtrip_depth[source_valid] = _world_to_camera_points(
        world_points[source_valid], target.world_from_camera
    )[:, 2]
    target_depth = np.asarray(target.depth_m, dtype=np.float64)
    observed = target_depth[ys, xs]
    with np.errstate(invalid="ignore"):
        visible = (
            source_valid
            & (roundtrip_depth > 0.0)
            & np.isfinite(observed)
            & (observed > 0.0)
            & (roundtrip_depth <= observed + target_depth_tolerance_m)
        )
    valid = source_valid & visible & (target_indices >= 0)
    return TokenCorrespondence(
        source_token_indices=np.arange(count, dtype=np.int64),
        target_token_indices=target_indices,
        source_pixels=source_pixels,
        target_pixels=target_pixels,
        world_points_m=world_points,
        valid_mask=valid,
    )


def correspond_tokens(
    source: ObservationFrame,
    target: ObservationFrame,
    source_grid: TokenGrid,
    target_grid: TokenGrid,
    *,
    target_depth_tolerance_m: float = 0.02,
) -> TokenCorrespondence:
    """Find target-token addresses for source tokens using metric correspondence."""

    if source.depth_m is None:
        raise ValueError("source observation requires depth_m for geometric correspondence")
    if (
        source_grid.image_height != source.intrinsics.height
        or source_grid.image_width != source.intrinsics.width
    ):
        raise ValueError("source grid dimensions must match source intrinsics")
    if (
        target_grid.image_height != target.intrinsics.height
        or target_grid.image_width != target.intrinsics.width
    ):
        raise ValueError("target grid dimensions must match target intrinsics")

    source_pixels = token_center_pixels(source_grid)
    source_xs = np.rint(source_pixels[:, 0]).astype(np.int64)
    source_ys = np.rint(source_pixels[:, 1]).astype(np.int64)
    source_xs = np.clip(source_xs, 0, source.intrinsics.width - 1)
    source_ys = np.clip(source_ys, 0, source.intrinsics.height - 1)
    source_depth = source.depth_m[source_ys, source_xs]
    source_valid = valid_depth_mask(source_depth.reshape(-1, 1)).reshape(-1)

    source_points_camera = np.full((source_grid.token_count, 3), np.nan, dtype=np.float64)
    source_points_camera[source_valid] = backproject_pixels(
        source_pixels[source_valid],
        source_depth[source_valid],
        source.intrinsics,
    )
    world_points = np.full_like(source_points_camera, np.nan)
    world_points[source_valid] = source.world_from_camera.transform_points(
        source_points_camera[source_valid]
    )
    target_camera_points = _world_to_camera_points(
        world_points[source_valid],
        target.world_from_camera,
    )
    target_projection = project_points(target_camera_points, target.intrinsics)

    target_pixels = np.full((source_grid.token_count, 2), np.nan, dtype=np.float64)
    target_pixels[source_valid] = target_projection.pixels
    target_indices = np.full(source_grid.token_count, -1, dtype=np.int64)
    target_indices[source_valid] = token_indices_for_pixels(target_projection.pixels, target_grid)

    visible = np.zeros(source_grid.token_count, dtype=np.bool_)
    visible[source_valid] = _visibility_mask_from_projection(
        target_projection,
        target.intrinsics,
        depth_m=target.depth_m,
        tolerance_m=target_depth_tolerance_m,
    )
    valid = source_valid & visible & (target_indices >= 0)

    return TokenCorrespondence(
        source_token_indices=np.arange(source_grid.token_count, dtype=np.int64),
        target_token_indices=target_indices,
        source_pixels=source_pixels,
        target_pixels=target_pixels,
        world_points_m=world_points,
        valid_mask=valid,
    )
