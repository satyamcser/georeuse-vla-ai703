import numpy as np

from georeuse.cache import NeuralStateCache
from georeuse.coherence import DepthCoherenceConfig, validate_entry_coherence
from georeuse.policy import CoherenceAwareGeometryReusePolicy
from georeuse.types import (
    CacheAddress,
    CacheEntry,
    CameraIntrinsics,
    CoherenceStatus,
    ObservationFrame,
    SE3Transform,
)


def make_observation(depth_value: float = 2.0) -> ObservationFrame:
    intrinsics = CameraIntrinsics(width=5, height=5, fx=4.0, fy=4.0, cx=2.0, cy=2.0)
    return ObservationFrame(
        rgb=np.zeros((5, 5, 3), dtype=np.uint8),
        depth_m=np.full((5, 5), depth_value, dtype=np.float64),
        intrinsics=intrinsics,
        world_from_camera=SE3Transform.identity(),
        timestamp_s=1.0,
    )


def make_entry(step: int = 0) -> CacheEntry:
    return CacheEntry(
        address=CacheAddress(layer=0, voxel=(0, 0, 16), token_index=12),
        state=np.ones((4,), dtype=np.float64),
        world_centroid_m=np.array([0.0, 0.0, 2.0], dtype=np.float64),
        created_step=step,
        coherence=CoherenceStatus.VALID,
    )


def test_validate_entry_coherence_accepts_matching_depth() -> None:
    decision = validate_entry_coherence(make_entry(), make_observation(), current_step=1)

    assert decision.coherent is True
    assert decision.status is CoherenceStatus.VALID
    assert decision.expected_depth_m == 2.0
    assert decision.observed_depth_m == 2.0


def test_validate_entry_coherence_rejects_occluding_surface() -> None:
    decision = validate_entry_coherence(make_entry(), make_observation(1.0), current_step=1)

    assert decision.coherent is False
    assert decision.status is CoherenceStatus.OCCLUDED


def test_validate_entry_coherence_rejects_moved_surface() -> None:
    decision = validate_entry_coherence(make_entry(), make_observation(3.0), current_step=1)

    assert decision.coherent is False
    assert decision.status is CoherenceStatus.MOVED


def test_validate_entry_coherence_rejects_invalid_depth_as_unknown() -> None:
    observation = make_observation()
    assert observation.depth_m is not None
    observation.depth_m[2, 2] = np.nan

    decision = validate_entry_coherence(make_entry(), observation, current_step=1)

    assert decision.coherent is False
    assert decision.status is CoherenceStatus.UNKNOWN


def test_validate_entry_coherence_rejects_stale_entry() -> None:
    decision = validate_entry_coherence(
        make_entry(step=0),
        make_observation(),
        current_step=3,
        config=DepthCoherenceConfig(max_age_steps=2),
    )

    assert decision.coherent is False
    assert decision.status is CoherenceStatus.STALE


def test_coherence_aware_geometry_policy_rejects_changed_depth() -> None:
    cache = NeuralStateCache()
    entry = make_entry()
    cache.insert(entry)
    policy = CoherenceAwareGeometryReusePolicy(
        observation=make_observation(3.0),
        current_step=1,
        coherence_config=DepthCoherenceConfig(depth_tolerance_m=0.01),
    )

    decision = policy.decide(cache, entry.address)

    assert decision.reuse is False
    assert "coherence moved" in decision.reason


def test_coherence_aware_geometry_policy_reuses_valid_depth() -> None:
    cache = NeuralStateCache()
    entry = make_entry()
    cache.insert(entry)
    policy = CoherenceAwareGeometryReusePolicy(observation=make_observation(), current_step=1)

    decision = policy.decide(cache, entry.address)

    assert decision.reuse is True
