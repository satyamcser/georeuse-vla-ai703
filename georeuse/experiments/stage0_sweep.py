"""Stage 0 synthetic sweep runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from georeuse.experiments.stage0_synthetic import (
    SyntheticCacheComparisonConfig,
    run_synthetic_cache_comparison,
)
from georeuse.logging import MetricRecord, RunArtifactWriter


@dataclass(frozen=True)
class SyntheticSweepConfig:
    """Parameter grid for Stage 0 synthetic cache-policy sweeps."""

    camera_shifts_x_m: tuple[float, ...] = (0.0, 0.25, 0.5)
    voxel_sizes_m: tuple[float, ...] = (0.125, 0.25)
    plane_depths_m: tuple[float, ...] = (1.5, 2.0)
    grid_sizes: tuple[int, ...] = (4,)
    image_width: int = 8
    image_height: int = 8
    focal_length_px: float = 8.0
    target_depth_tolerance_m: float = 0.01

    def __post_init__(self) -> None:
        if not self.camera_shifts_x_m:
            raise ValueError("camera_shifts_x_m must not be empty")
        if not self.voxel_sizes_m:
            raise ValueError("voxel_sizes_m must not be empty")
        if not self.plane_depths_m:
            raise ValueError("plane_depths_m must not be empty")
        if not self.grid_sizes:
            raise ValueError("grid_sizes must not be empty")
        if any(voxel <= 0.0 for voxel in self.voxel_sizes_m):
            raise ValueError("voxel sizes must be positive")
        if any(depth <= 0.0 for depth in self.plane_depths_m):
            raise ValueError("plane depths must be positive")
        if any(grid <= 0 for grid in self.grid_sizes):
            raise ValueError("grid sizes must be positive")


@dataclass(frozen=True)
class SyntheticSweepRow:
    """One policy result for one synthetic sweep point."""

    sweep_index: int
    camera_shift_x_m: float
    voxel_size_m: float
    plane_depth_m: float
    grid_size: int
    policy: str
    valid_correspondences: int
    token_moved_rate: float
    queries: int
    reuse_rate: float
    useful_reuse_rate: float
    false_reuse_rate: float
    miss_rate: float


@dataclass(frozen=True)
class SyntheticSweepAggregate:
    """Mean metrics for one policy across the sweep."""

    policy: str
    rows: int
    mean_reuse_rate: float
    mean_useful_reuse_rate: float
    mean_false_reuse_rate: float
    mean_miss_rate: float
    mean_token_moved_rate: float


@dataclass(frozen=True)
class SyntheticSweepResult:
    """Full Stage 0 synthetic sweep result."""

    config: SyntheticSweepConfig
    row_count: int
    aggregate: list[SyntheticSweepAggregate]
    run_dir: str | None = None


def run_synthetic_sweep(
    config: SyntheticSweepConfig,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
) -> SyntheticSweepResult:
    """Run a deterministic synthetic parameter sweep and optionally log artifacts."""

    rows: list[SyntheticSweepRow] = []
    for sweep_index, comparison_config in enumerate(_comparison_configs(config)):
        comparison = run_synthetic_cache_comparison(comparison_config)
        for summary in comparison.policy_summaries:
            rows.append(
                SyntheticSweepRow(
                    sweep_index=sweep_index,
                    camera_shift_x_m=comparison_config.target_camera_shift_x_m,
                    voxel_size_m=comparison_config.voxel_size_m,
                    plane_depth_m=comparison_config.plane_depth_m,
                    grid_size=comparison_config.grid_rows,
                    policy=summary.policy,
                    valid_correspondences=comparison.valid_correspondences,
                    token_moved_rate=comparison.token_moved_rate,
                    queries=summary.queries,
                    reuse_rate=summary.reuse_rate,
                    useful_reuse_rate=summary.useful_reuse_rate,
                    false_reuse_rate=summary.false_reuse_rate,
                    miss_rate=summary.miss_rate,
                )
            )

    aggregate = _aggregate_rows(rows)
    result = SyntheticSweepResult(config=config, row_count=len(rows), aggregate=aggregate)
    if run_root is None:
        return result

    writer = RunArtifactWriter(
        run_root=run_root,
        experiment="stage0-synthetic-sweep",
        run_id=run_id,
        config=asdict(config),
        metadata={"runner": "georeuse.experiments.stage0_sweep"},
    )
    writer.start()
    writer.write_artifact_json("rows.json", [asdict(row) for row in rows])
    writer.write_artifact_json("aggregate.json", [asdict(item) for item in aggregate])
    for item in aggregate:
        writer.append_metric(
            MetricRecord(
                step=0,
                name="mean_useful_reuse_rate",
                value=item.mean_useful_reuse_rate,
                split=item.policy,
            )
        )
        writer.append_metric(
            MetricRecord(
                step=0,
                name="mean_false_reuse_rate",
                value=item.mean_false_reuse_rate,
                split=item.policy,
            )
        )
    writer.finalize()
    return SyntheticSweepResult(
        config=result.config,
        row_count=result.row_count,
        aggregate=result.aggregate,
        run_dir=str(writer.paths.root),
    )


def _comparison_configs(config: SyntheticSweepConfig) -> list[SyntheticCacheComparisonConfig]:
    configs: list[SyntheticCacheComparisonConfig] = []
    for camera_shift_x_m, voxel_size_m, plane_depth_m, grid_size in product(
        config.camera_shifts_x_m,
        config.voxel_sizes_m,
        config.plane_depths_m,
        config.grid_sizes,
    ):
        configs.append(
            SyntheticCacheComparisonConfig(
                image_width=config.image_width,
                image_height=config.image_height,
                grid_rows=grid_size,
                grid_cols=grid_size,
                focal_length_px=config.focal_length_px,
                plane_depth_m=plane_depth_m,
                target_camera_shift_x_m=camera_shift_x_m,
                voxel_size_m=voxel_size_m,
                target_depth_tolerance_m=config.target_depth_tolerance_m,
            )
        )
    return configs


def _aggregate_rows(rows: list[SyntheticSweepRow]) -> list[SyntheticSweepAggregate]:
    policies = sorted({row.policy for row in rows})
    aggregate: list[SyntheticSweepAggregate] = []
    for policy in policies:
        policy_rows = [row for row in rows if row.policy == policy]
        aggregate.append(
            SyntheticSweepAggregate(
                policy=policy,
                rows=len(policy_rows),
                mean_reuse_rate=_mean([row.reuse_rate for row in policy_rows]),
                mean_useful_reuse_rate=_mean(
                    [row.useful_reuse_rate for row in policy_rows]
                ),
                mean_false_reuse_rate=_mean(
                    [row.false_reuse_rate for row in policy_rows]
                ),
                mean_miss_rate=_mean([row.miss_rate for row in policy_rows]),
                mean_token_moved_rate=_mean(
                    [row.token_moved_rate for row in policy_rows]
                ),
            )
        )
    return aggregate


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
