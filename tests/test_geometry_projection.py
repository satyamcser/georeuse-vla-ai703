import numpy as np
import pytest

from georeuse.geometry import (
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
from georeuse.types import CameraIntrinsics, ObservationFrame, SE3Transform, TokenGrid


def test_valid_depth_mask_filters_invalid_values() -> None:
    depth = np.array([[1.0, 0.0], [np.nan, 3.0]], dtype=np.float64)

    mask = valid_depth_mask(depth, max_depth_m=2.0)

    np.testing.assert_array_equal(mask, np.array([[True, False], [False, False]]))


def test_backproject_project_round_trip_pixels() -> None:
    intrinsics = CameraIntrinsics(width=8, height=6, fx=4.0, fy=4.0, cx=3.5, cy=2.5)
    pixels = np.array([[3.5, 2.5], [5.5, 4.5]], dtype=np.float64)
    depth = np.array([2.0, 4.0], dtype=np.float64)

    points = backproject_pixels(pixels, depth, intrinsics)
    projection = project_points(points, intrinsics)

    np.testing.assert_allclose(projection.pixels, pixels)
    np.testing.assert_allclose(projection.depth_m, depth)
    np.testing.assert_array_equal(projection.in_bounds, np.array([True, True]))


def test_backproject_depth_image_returns_masked_world_points() -> None:
    intrinsics = CameraIntrinsics(width=3, height=2, fx=2.0, fy=2.0, cx=1.0, cy=0.5)
    depth = np.array([[1.0, 0.0, 2.0], [np.nan, 3.0, 0.0]], dtype=np.float64)
    world_from_camera = SE3Transform(
        rotation=np.eye(3, dtype=np.float64),
        translation=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )

    points, pixels = backproject_depth_image(
        depth,
        intrinsics,
        world_from_camera=world_from_camera,
    )

    assert points.shape == (3, 3)
    assert pixels.shape == (3, 2)
    np.testing.assert_allclose(points[0], np.array([0.5, -0.25, 1.0]))


def test_project_world_points_uses_camera_pose() -> None:
    intrinsics = CameraIntrinsics(width=10, height=10, fx=5.0, fy=5.0, cx=5.0, cy=5.0)
    world_from_camera = SE3Transform(
        rotation=np.eye(3, dtype=np.float64),
        translation=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    world_point = np.array([[1.0, 0.0, 2.0]], dtype=np.float64)

    projection = project_world_points(world_point, world_from_camera, intrinsics)

    np.testing.assert_allclose(projection.pixels, np.array([[5.0, 5.0]]))
    np.testing.assert_array_equal(projection.in_bounds, np.array([True]))


def test_visibility_mask_uses_depth_occlusion() -> None:
    intrinsics = CameraIntrinsics(width=5, height=5, fx=4.0, fy=4.0, cx=2.0, cy=2.0)
    points = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    depth = np.full((5, 5), 1.2, dtype=np.float64)

    visible = visibility_mask(points, intrinsics, depth_m=depth, tolerance_m=0.05)

    np.testing.assert_array_equal(visible, np.array([True, False]))


def test_token_indices_for_pixels_marks_out_of_bounds() -> None:
    grid = TokenGrid(rows=2, cols=2, image_height=100, image_width=100)
    pixels = np.array([[25.0, 25.0], [75.0, 25.0], [99.9, 99.9], [100.0, 0.0]], dtype=np.float64)

    indices = token_indices_for_pixels(pixels, grid)

    np.testing.assert_array_equal(indices, np.array([0, 1, 3, -1]))


def test_token_center_pixels_returns_independent_cached_copy() -> None:
    grid = TokenGrid(rows=2, cols=2, image_height=100, image_width=100)

    first = token_center_pixels(grid)
    first[0, 0] = -1.0
    second = token_center_pixels(grid)

    np.testing.assert_allclose(
        second,
        np.array(
            [
                [25.0, 25.0],
                [75.0, 25.0],
                [25.0, 75.0],
                [75.0, 75.0],
            ],
            dtype=np.float64,
        ),
    )


def test_correspond_tokens_finds_shifted_physical_region() -> None:
    intrinsics = CameraIntrinsics(width=4, height=4, fx=4.0, fy=4.0, cx=1.5, cy=1.5)
    grid = TokenGrid(rows=4, cols=4, image_height=4, image_width=4)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    depth = np.full((4, 4), 2.0, dtype=np.float64)
    source = ObservationFrame(
        rgb=rgb,
        depth_m=depth,
        intrinsics=intrinsics,
        world_from_camera=SE3Transform.identity(),
        timestamp_s=0.0,
    )
    target = ObservationFrame(
        rgb=rgb,
        depth_m=depth,
        intrinsics=intrinsics,
        world_from_camera=SE3Transform(
            rotation=np.eye(3, dtype=np.float64),
            translation=np.array([0.5, 0.0, 0.0], dtype=np.float64),
        ),
        timestamp_s=1.0,
    )

    correspondence = correspond_tokens(source, target, grid, grid, target_depth_tolerance_m=0.01)

    assert correspondence.valid_mask[10]
    assert correspondence.target_token_indices[10] == 9
    assert correspondence.target_token_indices[10] != 10


def test_correspond_tokens_requires_source_depth() -> None:
    intrinsics = CameraIntrinsics(width=2, height=2, fx=2.0, fy=2.0, cx=0.5, cy=0.5)
    grid = TokenGrid(rows=2, cols=2, image_height=2, image_width=2)
    frame = ObservationFrame(
        rgb=np.zeros((2, 2, 3), dtype=np.uint8),
        depth_m=None,
        intrinsics=intrinsics,
        world_from_camera=SE3Transform.identity(),
        timestamp_s=0.0,
    )

    with pytest.raises(ValueError, match="requires depth"):
        correspond_tokens(frame, frame, grid, grid)
