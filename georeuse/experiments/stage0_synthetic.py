"""Synthetic cache-policy comparison for the Stage 0 premise study."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from georeuse.cache import NeuralStateCache
from georeuse.coherence import DepthCoherenceConfig
from georeuse.geometry import TokenCorrespondence, correspond_tokens
from georeuse.logging import MetricRecord, RunArtifactWriter
from georeuse.policy import (
    CoherenceAwareGeometryReusePolicy,
    GeometryAddressReusePolicy,
    ImageTokenReusePolicy,
    NoReusePolicy,
    ReusePolicy,
)
from georeuse.types import (
    CacheAddress,
    CacheEntry,
    CameraIntrinsics,
    CoherenceStatus,
    FloatArray,
    ObservationFrame,
    SE3Transform,
    TokenGrid,
)


@dataclass(frozen=True)
class SyntheticCacheComparisonConfig:
    """Configuration for a planar cross-view token-reuse experiment."""

    image_width: int = 8
    image_height: int = 8
    grid_rows: int = 4
    grid_cols: int = 4
    focal_length_px: float = 8.0
    plane_depth_m: float = 2.0
    target_camera_shift_x_m: float = 0.5
    voxel_size_m: float = 0.125
    layer: int = 0
    state_dim: int = 4
    target_depth_tolerance_m: float = 0.01
    target_depth_delta_m: float = 0.0
    invalid_target_depth: bool = False
    coherence_depth_tolerance_m: float = 0.02
    use_clean_correspondence_depth: bool = False


@dataclass(frozen=True)
class PolicySummary:
    """Aggregated outcome for one reuse policy."""

    policy: str
    queries: int
    reuse_count: int
    useful_reuse_count: int
    false_reuse_count: int
    miss_count: int
    reuse_rate: float
    useful_reuse_rate: float
    false_reuse_rate: float
    miss_rate: float


@dataclass(frozen=True)
class SyntheticCacheComparisonResult:
    """Full synthetic comparison result."""

    config: SyntheticCacheComparisonConfig
    valid_correspondences: int
    token_moved_count: int
    token_moved_rate: float
    policy_summaries: list[PolicySummary]
    run_dir: str | None = None


def run_synthetic_cache_comparison(
    config: SyntheticCacheComparisonConfig,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
) -> SyntheticCacheComparisonResult:
    """Run a deterministic synthetic comparison and optionally write artifacts."""

    source, target, grid = _make_planar_observations(config)
    correspondence_target = target
    if config.use_clean_correspondence_depth:
        _, correspondence_target, _ = _make_planar_observations(
            replace(
                config,
                target_depth_delta_m=0.0,
                invalid_target_depth=False,
                use_clean_correspondence_depth=False,
            )
        )
    correspondence = correspond_tokens(
        source,
        correspondence_target,
        grid,
        grid,
        target_depth_tolerance_m=config.target_depth_tolerance_m,
    )
    cache = _seed_source_cache(config, correspondence)
    query_addresses = _target_query_addresses(config, correspondence)
    moved_mask = correspondence.valid_mask & (
        correspondence.source_token_indices != correspondence.target_token_indices
    )

    policies: dict[str, ReusePolicy] = {
        "no_cache": NoReusePolicy(),
        "image_token": ImageTokenReusePolicy(),
        "geometry_address": GeometryAddressReusePolicy(),
        "coherence_geometry": CoherenceAwareGeometryReusePolicy(
            observation=target,
            current_step=1,
            coherence_config=DepthCoherenceConfig(
                depth_tolerance_m=config.coherence_depth_tolerance_m
            ),
        ),
    }
    summaries = [
        _evaluate_policy(name, policy, cache, query_addresses) for name, policy in policies.items()
    ]
    result = SyntheticCacheComparisonResult(
        config=config,
        valid_correspondences=len(query_addresses),
        token_moved_count=int(np.count_nonzero(moved_mask)),
        token_moved_rate=_rate(int(np.count_nonzero(moved_mask)), len(query_addresses)),
        policy_summaries=summaries,
    )

    if run_root is None:
        return result

    writer = RunArtifactWriter(
        run_root=run_root,
        experiment="stage0-synthetic-cache-comparison",
        run_id=run_id,
        config=asdict(config),
        metadata={"runner": "georeuse.experiments.stage0_synthetic"},
    )
    writer.start()
    writer.write_artifact_json("summary.json", _result_payload(result))
    writer.write_artifact_json("correspondence.json", _correspondence_payload(correspondence))
    for summary in summaries:
        writer.append_metric(
            MetricRecord(
                step=0,
                name="useful_reuse_rate",
                value=summary.useful_reuse_rate,
                split=summary.policy,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=0,
                name="false_reuse_rate",
                value=summary.false_reuse_rate,
                split=summary.policy,
            )
        )
    writer.append_metric(
        MetricRecord(
            step=0,
            name="token_moved_rate",
            value=result.token_moved_rate,
            split="correspondence",
        )
    )
    writer.finalize()
    return SyntheticCacheComparisonResult(
        config=result.config,
        valid_correspondences=result.valid_correspondences,
        token_moved_count=result.token_moved_count,
        token_moved_rate=result.token_moved_rate,
        policy_summaries=result.policy_summaries,
        run_dir=str(writer.paths.root),
    )


def _make_planar_observations(
    config: SyntheticCacheComparisonConfig,
) -> tuple[ObservationFrame, ObservationFrame, TokenGrid]:
    intrinsics = CameraIntrinsics(
        width=config.image_width,
        height=config.image_height,
        fx=config.focal_length_px,
        fy=config.focal_length_px,
        cx=(config.image_width - 1) / 2.0,
        cy=(config.image_height - 1) / 2.0,
    )
    grid = TokenGrid(
        rows=config.grid_rows,
        cols=config.grid_cols,
        image_height=config.image_height,
        image_width=config.image_width,
    )
    rgb = np.zeros((config.image_height, config.image_width, 3), dtype=np.uint8)
    source_depth = np.full(
        (config.image_height, config.image_width),
        config.plane_depth_m,
        dtype=np.float64,
    )
    target_depth = np.full(
        (config.image_height, config.image_width),
        config.plane_depth_m + config.target_depth_delta_m,
        dtype=np.float64,
    )
    if config.invalid_target_depth:
        target_depth[:, :] = 0.0
    source = ObservationFrame(
        rgb=rgb,
        depth_m=source_depth,
        intrinsics=intrinsics,
        world_from_camera=SE3Transform.identity(),
        timestamp_s=0.0,
    )
    target = ObservationFrame(
        rgb=rgb,
        depth_m=target_depth,
        intrinsics=intrinsics,
        world_from_camera=SE3Transform(
            rotation=np.eye(3, dtype=np.float64),
            translation=np.array([config.target_camera_shift_x_m, 0.0, 0.0], dtype=np.float64),
        ),
        timestamp_s=1.0,
    )
    return source, target, grid


def _seed_source_cache(
    config: SyntheticCacheComparisonConfig,
    correspondence: TokenCorrespondence,
) -> NeuralStateCache:
    cache = NeuralStateCache()
    valid_indices = np.flatnonzero(correspondence.valid_mask)
    for source_token in valid_indices:
        voxel = _voxel_from_world(correspondence.world_points_m[source_token], config.voxel_size_m)
        address = CacheAddress(
            layer=config.layer,
            voxel=voxel,
            token_index=int(correspondence.source_token_indices[source_token]),
        )
        state = np.full((config.state_dim,), float(source_token), dtype=np.float64)
        cache.insert(
            CacheEntry(
                address=address,
                state=state,
                world_centroid_m=correspondence.world_points_m[source_token],
                created_step=0,
                coherence=CoherenceStatus.VALID,
            )
        )
    return cache


def _target_query_addresses(
    config: SyntheticCacheComparisonConfig,
    correspondence: TokenCorrespondence,
) -> list[CacheAddress]:
    addresses: list[CacheAddress] = []
    valid_indices = np.flatnonzero(correspondence.valid_mask)
    for source_token in valid_indices:
        addresses.append(
            CacheAddress(
                layer=config.layer,
                voxel=_voxel_from_world(
                    correspondence.world_points_m[source_token],
                    config.voxel_size_m,
                ),
                token_index=int(correspondence.target_token_indices[source_token]),
            )
        )
    return addresses


def _evaluate_policy(
    name: str,
    policy: ReusePolicy,
    cache: NeuralStateCache,
    query_addresses: list[CacheAddress],
) -> PolicySummary:
    reuse_count = 0
    useful_reuse_count = 0
    false_reuse_count = 0
    for query in query_addresses:
        decision = policy.decide(cache, query)
        if not decision.reuse:
            continue
        reuse_count += 1
        if decision.address.voxel == query.voxel:
            useful_reuse_count += 1
        else:
            false_reuse_count += 1
    queries = len(query_addresses)
    miss_count = queries - reuse_count
    return PolicySummary(
        policy=name,
        queries=queries,
        reuse_count=reuse_count,
        useful_reuse_count=useful_reuse_count,
        false_reuse_count=false_reuse_count,
        miss_count=miss_count,
        reuse_rate=_rate(reuse_count, queries),
        useful_reuse_rate=_rate(useful_reuse_count, queries),
        false_reuse_rate=_rate(false_reuse_count, queries),
        miss_rate=_rate(miss_count, queries),
    )


def _voxel_from_world(point_m: FloatArray, voxel_size_m: float) -> tuple[int, int, int]:
    if voxel_size_m <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    point = np.asarray(point_m, dtype=np.float64)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("point_m must be a finite 3D point")
    quantized = np.floor(point / voxel_size_m).astype(np.int64)
    return (int(quantized[0]), int(quantized[1]), int(quantized[2]))


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _result_payload(result: SyntheticCacheComparisonResult) -> dict[str, object]:
    return {
        "config": asdict(result.config),
        "valid_correspondences": result.valid_correspondences,
        "token_moved_count": result.token_moved_count,
        "token_moved_rate": result.token_moved_rate,
        "policy_summaries": [asdict(summary) for summary in result.policy_summaries],
    }


def _correspondence_payload(correspondence: TokenCorrespondence) -> dict[str, object]:
    valid_indices = np.flatnonzero(correspondence.valid_mask)
    return {
        "source_token_indices": correspondence.source_token_indices[valid_indices],
        "target_token_indices": correspondence.target_token_indices[valid_indices],
        "world_points_m": correspondence.world_points_m[valid_indices],
        "target_pixels": correspondence.target_pixels[valid_indices],
    }
