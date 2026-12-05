import json
from pathlib import Path

from georeuse.experiments.stage0_synthetic import (
    SyntheticCacheComparisonConfig,
    run_synthetic_cache_comparison,
)


def summaries_by_policy(result: object) -> dict[str, object]:
    return {summary.policy: summary for summary in result.policy_summaries}


def test_synthetic_comparison_shows_geometry_advantage() -> None:
    result = run_synthetic_cache_comparison(SyntheticCacheComparisonConfig())
    summaries = summaries_by_policy(result)

    assert result.valid_correspondences > 0
    assert result.token_moved_count > 0
    assert summaries["no_cache"].reuse_count == 0
    assert summaries["geometry_address"].useful_reuse_count == result.valid_correspondences
    assert summaries["geometry_address"].false_reuse_count == 0
    assert summaries["coherence_geometry"].useful_reuse_count == result.valid_correspondences
    assert summaries["coherence_geometry"].false_reuse_count == 0
    assert summaries["image_token"].false_reuse_count > 0
    assert (
        summaries["image_token"].useful_reuse_count
        < summaries["geometry_address"].useful_reuse_count
    )


def test_synthetic_comparison_writes_run_artifacts(tmp_path: Path) -> None:
    result = run_synthetic_cache_comparison(
        SyntheticCacheComparisonConfig(),
        run_root=tmp_path,
        run_id="unit",
    )

    assert result.run_dir is not None
    run_dir = Path(result.run_dir)
    assert run_dir == tmp_path / "stage0-synthetic-cache-comparison" / "unit"
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "artifacts" / "summary.json").is_file()
    assert (run_dir / "artifacts" / "correspondence.json").is_file()

    summary = json.loads((run_dir / "artifacts" / "summary.json").read_text(encoding="utf-8"))
    assert summary["valid_correspondences"] == result.valid_correspondences
    assert len(summary["policy_summaries"]) == 4

    metric_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metric_lines) == 9


def test_synthetic_comparison_coherence_rejects_changed_depth() -> None:
    result = run_synthetic_cache_comparison(
        SyntheticCacheComparisonConfig(target_depth_delta_m=1.0)
    )
    summaries = summaries_by_policy(result)

    assert summaries["geometry_address"].useful_reuse_count == result.valid_correspondences
    assert summaries["coherence_geometry"].reuse_count == 0
    assert summaries["coherence_geometry"].miss_count == result.valid_correspondences


def test_synthetic_comparison_coherence_rejects_invalid_depth() -> None:
    result = run_synthetic_cache_comparison(
        SyntheticCacheComparisonConfig(invalid_target_depth=True)
    )
    summaries = summaries_by_policy(result)

    assert summaries["geometry_address"].useful_reuse_count == result.valid_correspondences
    assert summaries["coherence_geometry"].reuse_count == 0
