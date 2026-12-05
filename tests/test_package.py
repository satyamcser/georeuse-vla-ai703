import numpy as np
import pytest

from georeuse import __version__
from georeuse.types import (
    CacheAddress,
    CacheEntry,
    CameraIntrinsics,
    CoherenceStatus,
    ObservationFrame,
    ReuseDecision,
    SE3Transform,
    TokenGrid,
)


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_camera_intrinsics_matrix() -> None:
    intrinsics = CameraIntrinsics(width=640, height=480, fx=500.0, fy=501.0, cx=320.0, cy=240.0)

    assert intrinsics.matrix.shape == (3, 3)
    assert intrinsics.matrix[0, 0] == 500.0
    assert intrinsics.matrix[1, 2] == 240.0


def test_se3_inverse_round_trip() -> None:
    transform = SE3Transform(
        rotation=np.eye(3, dtype=np.float64),
        translation=np.array([0.2, -0.1, 0.4], dtype=np.float64),
    )
    points = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0]], dtype=np.float64)

    moved = transform.transform_points(points)
    recovered = transform.inverse().transform_points(moved)

    np.testing.assert_allclose(recovered, points)


def test_se3_rejects_non_rigid_rotation() -> None:
    with pytest.raises(ValueError, match="orthonormal"):
        SE3Transform(rotation=np.diag([2.0, 1.0, 1.0]), translation=np.zeros(3))


def test_token_grid_center_pixels() -> None:
    grid = TokenGrid(rows=2, cols=4, image_height=100, image_width=200)

    assert grid.token_count == 8
    assert grid.center_pixel(0, 0) == (25.0, 25.0)
    assert grid.center_pixel(1, 3) == (175.0, 75.0)


def test_observation_frame_validates_rgb_and_depth_shapes() -> None:
    intrinsics = CameraIntrinsics(width=4, height=3, fx=2.0, fy=2.0, cx=1.5, cy=1.0)
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    depth = np.ones((3, 4), dtype=np.float32)

    frame = ObservationFrame(
        rgb=rgb,
        depth_m=depth,
        intrinsics=intrinsics,
        world_from_camera=SE3Transform.identity(),
        timestamp_s=1.0,
    )

    assert frame.depth_m is not None
    assert frame.depth_m.shape == (3, 4)

    with pytest.raises(ValueError, match="rgb shape"):
        ObservationFrame(
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            depth_m=depth,
            intrinsics=intrinsics,
            world_from_camera=SE3Transform.identity(),
            timestamp_s=1.0,
        )


def test_cache_entry_and_reuse_decision_validation() -> None:
    address = CacheAddress(layer=3, voxel=(1, -2, 5), token_index=7)
    entry = CacheEntry(
        address=address,
        state=np.ones((2, 4), dtype=np.float32),
        world_centroid_m=np.array([0.1, 0.2, 0.3], dtype=np.float64),
        created_step=11,
        coherence=CoherenceStatus.VALID,
    )
    decision = ReuseDecision(reuse=True, address=entry.address, reason="geometry match", score=0.9)

    assert entry.coherence is CoherenceStatus.VALID
    assert decision.reuse is True

    with pytest.raises(ValueError, match="reason"):
        ReuseDecision(reuse=False, address=address, reason="")
