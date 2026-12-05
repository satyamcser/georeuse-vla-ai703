import json
from pathlib import Path

import pytest

from georeuse.experiments.stage0_sweep import SyntheticSweepConfig, run_synthetic_sweep


def aggregate_by_policy(result: object) -> dict[str, object]:
    return {item.policy: item for item in result.aggregate}


def test_synthetic_sweep_aggregates_policy_metrics() -> None:
    result = run_synthetic_sweep(
        SyntheticSweepConfig(
            camera_shifts_x_m=(0.0, 0.5),
            voxel_sizes_m=(0.125,),
            plane_depths_m=(2.0,),
            grid_sizes=(4,),
        )
    )
    aggregate = aggregate_by_policy(result)

    assert result.row_count == 8
    assert aggregate["geometry_address"].mean_useful_reuse_rate > aggregate[
        "image_token"
    ].mean_useful_reuse_rate
    assert aggregate["coherence_geometry"].mean_useful_reuse_rate == aggregate[
        "geometry_address"
    ].mean_useful_reuse_rate
    assert aggregate["geometry_address"].mean_false_reuse_rate == 0.0
    assert aggregate["image_token"].mean_false_reuse_rate > 0.0
    assert aggregate["no_cache"].mean_reuse_rate == 0.0


def test_synthetic_sweep_writes_artifacts(tmp_path: Path) -> None:
    result = run_synthetic_sweep(
        SyntheticSweepConfig(
            camera_shifts_x_m=(0.0, 0.5),
            voxel_sizes_m=(0.125,),
            plane_depths_m=(2.0,),
            grid_sizes=(4,),
        ),
        run_root=tmp_path,
        run_id="unit",
    )

    assert result.run_dir is not None
    run_dir = Path(result.run_dir)
    assert run_dir == tmp_path / "stage0-synthetic-sweep" / "unit"
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "artifacts" / "rows.json").is_file()
    assert (run_dir / "artifacts" / "aggregate.json").is_file()

    rows = json.loads((run_dir / "artifacts" / "rows.json").read_text(encoding="utf-8"))
    aggregate = json.loads(
        (run_dir / "artifacts" / "aggregate.json").read_text(encoding="utf-8")
    )
    assert len(rows) == result.row_count
    assert {item["policy"] for item in aggregate} == {
        "coherence_geometry",
        "geometry_address",
        "image_token",
        "no_cache",
    }
    assert len((run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 8


def test_synthetic_sweep_rejects_empty_parameter_axes() -> None:
    with pytest.raises(ValueError, match="camera_shifts_x_m"):
        SyntheticSweepConfig(camera_shifts_x_m=())
