import json
from pathlib import Path

from georeuse.experiments.stage0_coherence import CoherenceStressConfig, run_coherence_stress


def rows_by_case_policy(result: object) -> dict[tuple[str, str], object]:
    return {(row.case, row.policy): row for row in result.rows}


def test_coherence_stress_rejects_physical_changes() -> None:
    result = run_coherence_stress(CoherenceStressConfig())
    rows = rows_by_case_policy(result)

    assert rows[("clean", "coherence_geometry")].reuse_rate == 1.0
    assert rows[("clean", "coherence_geometry")].rejection_rate == 0.0
    assert rows[("moved_farther", "geometry_address")].reuse_rate == 1.0
    assert rows[("moved_farther", "coherence_geometry")].reuse_rate == 0.0
    assert rows[("moved_farther", "coherence_geometry")].rejection_rate == 1.0
    assert rows[("occluded_nearer", "geometry_address")].reuse_rate == 1.0
    assert rows[("occluded_nearer", "coherence_geometry")].reuse_rate == 0.0
    assert rows[("occluded_nearer", "coherence_geometry")].rejection_rate == 1.0
    assert rows[("invalid_depth", "geometry_address")].reuse_rate == 1.0
    assert rows[("invalid_depth", "coherence_geometry")].reuse_rate == 0.0
    assert rows[("invalid_depth", "coherence_geometry")].rejection_rate == 1.0


def test_coherence_stress_writes_artifacts(tmp_path: Path) -> None:
    result = run_coherence_stress(CoherenceStressConfig(), run_root=tmp_path, run_id="unit")

    assert result.run_dir is not None
    run_dir = Path(result.run_dir)
    assert run_dir == tmp_path / "stage0-coherence-stress" / "unit"
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "artifacts" / "rows.json").is_file()

    rows = json.loads((run_dir / "artifacts" / "rows.json").read_text(encoding="utf-8"))
    assert len(rows) == len(result.rows)
    assert len((run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 4
