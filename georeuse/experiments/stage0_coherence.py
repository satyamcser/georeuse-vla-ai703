"""Stage 0 synthetic physical-coherence stress runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from georeuse.experiments.stage0_synthetic import (
    PolicySummary,
    SyntheticCacheComparisonConfig,
    run_synthetic_cache_comparison,
)
from georeuse.logging import MetricRecord, RunArtifactWriter


@dataclass(frozen=True)
class CoherenceStressCase:
    """One synthetic physical-coherence stress case."""

    name: str
    target_depth_delta_m: float = 0.0
    invalid_target_depth: bool = False


@dataclass(frozen=True)
class CoherenceStressConfig:
    """Configuration for synthetic coherence stress experiments."""

    base: SyntheticCacheComparisonConfig = SyntheticCacheComparisonConfig()
    cases: tuple[CoherenceStressCase, ...] = (
        CoherenceStressCase(name="clean"),
        CoherenceStressCase(name="moved_farther", target_depth_delta_m=1.0),
        CoherenceStressCase(name="occluded_nearer", target_depth_delta_m=-0.75),
        CoherenceStressCase(name="invalid_depth", invalid_target_depth=True),
    )

    def __post_init__(self) -> None:
        if not self.cases:
            raise ValueError("cases must not be empty")


@dataclass(frozen=True)
class CoherenceStressRow:
    """One policy result for one coherence stress case."""

    case: str
    policy: str
    valid_correspondences: int
    reuse_rate: float
    useful_reuse_rate: float
    false_reuse_rate: float
    miss_rate: float
    rejection_rate: float


@dataclass(frozen=True)
class CoherenceStressResult:
    """Full synthetic coherence stress result."""

    config: CoherenceStressConfig
    rows: list[CoherenceStressRow]
    run_dir: str | None = None


def run_coherence_stress(
    config: CoherenceStressConfig,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
) -> CoherenceStressResult:
    rows: list[CoherenceStressRow] = []
    for case in config.cases:
        comparison_config = replace(
            config.base,
            target_depth_delta_m=case.target_depth_delta_m,
            invalid_target_depth=case.invalid_target_depth,
            use_clean_correspondence_depth=True,
        )
        comparison = run_synthetic_cache_comparison(comparison_config)
        for summary in comparison.policy_summaries:
            rows.append(_row_from_summary(case.name, comparison.valid_correspondences, summary))

    result = CoherenceStressResult(config=config, rows=rows)
    if run_root is None:
        return result

    writer = RunArtifactWriter(
        run_root=run_root,
        experiment="stage0-coherence-stress",
        run_id=run_id,
        config=_config_payload(config),
        metadata={"runner": "georeuse.experiments.stage0_coherence"},
    )
    writer.start()
    writer.write_artifact_json("rows.json", [asdict(row) for row in rows])
    for row in rows:
        if row.policy != "coherence_geometry":
            continue
        writer.append_metric(
            MetricRecord(
                step=0,
                name="coherence_rejection_rate",
                value=row.rejection_rate,
                split=row.case,
            )
        )
    writer.finalize()
    return CoherenceStressResult(
        config=result.config,
        rows=result.rows,
        run_dir=str(writer.paths.root),
    )


def _row_from_summary(
    case: str,
    valid_correspondences: int,
    summary: PolicySummary,
) -> CoherenceStressRow:
    return CoherenceStressRow(
        case=case,
        policy=summary.policy,
        valid_correspondences=valid_correspondences,
        reuse_rate=summary.reuse_rate,
        useful_reuse_rate=summary.useful_reuse_rate,
        false_reuse_rate=summary.false_reuse_rate,
        miss_rate=summary.miss_rate,
        rejection_rate=summary.miss_rate if summary.policy == "coherence_geometry" else 0.0,
    )


def _config_payload(config: CoherenceStressConfig) -> dict[str, object]:
    return {
        "base": asdict(config.base),
        "cases": [asdict(case) for case in config.cases],
    }
