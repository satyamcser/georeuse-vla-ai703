import json
from pathlib import Path

import numpy as np
import pytest

from georeuse.logging import (
    MetricRecord,
    RunArtifactWriter,
    build_run_id,
    canonical_json_bytes,
    normalize_json,
    safe_run_component,
    sha256_bytes,
)


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def test_safe_run_component_normalizes_names() -> None:
    assert safe_run_component(" stage 0 / geometry ") == "stage-0-geometry"
    with pytest.raises(ValueError, match="non-empty"):
        safe_run_component(" ")


def test_build_run_id_is_deterministic_with_timestamp() -> None:
    run_id = build_run_id("stage 0", created_utc="2026-09-23T10:11:12+00:00")

    assert run_id == "stage-0-20260923T101112Z"


def test_normalize_json_converts_numpy_values() -> None:
    payload = {
        "scalar": np.float64(1.5),
        "array": np.array([1, 2, 3], dtype=np.int64),
        "nested": (np.bool_(True),),
    }

    assert normalize_json(payload) == {
        "scalar": 1.5,
        "array": [1, 2, 3],
        "nested": [True],
    }


def test_normalize_json_rejects_non_finite_float() -> None:
    with pytest.raises(ValueError, match="finite"):
        normalize_json(float("nan"))


def test_canonical_json_hash_is_order_invariant() -> None:
    left = canonical_json_bytes({"b": 2, "a": 1})
    right = canonical_json_bytes({"a": 1, "b": 2})

    assert left == right
    assert sha256_bytes(left) == sha256_bytes(right)


def test_run_artifact_writer_creates_manifest_config_metrics_and_artifacts(
    tmp_path: Path,
) -> None:
    writer = RunArtifactWriter(
        run_root=tmp_path,
        experiment="stage 0 geometry",
        run_id="manual run",
        created_utc="2026-09-23T10:00:00+00:00",
        config={"threshold": np.float64(0.25), "layers": [1, 2]},
        metadata={"host": "unit-test"},
    )

    manifest = writer.start()
    writer.append_metric(MetricRecord(step=0, name="cache_hit_rate", value=0.5, split="synthetic"))
    artifact_path = writer.write_artifact_json("summary/result.json", {"ok": True})
    final_manifest = writer.finalize(
        status="completed",
        finished_utc="2026-09-23T10:01:00+00:00",
    )

    assert manifest.status == "created"
    assert final_manifest.status == "completed"
    assert writer.paths.root == tmp_path / "stage-0-geometry" / "manual-run"
    assert read_json(writer.paths.config_json) == {"layers": [1, 2], "threshold": 0.25}
    manifest_json = read_json(writer.paths.manifest_json)
    assert isinstance(manifest_json, dict)
    assert manifest_json["config_sha256"] == sha256_bytes(
        canonical_json_bytes({"layers": [1, 2], "threshold": 0.25})
    )
    assert manifest_json["metadata"] == {"host": "unit-test"}
    assert manifest_json["finished_utc"] == "2026-09-23T10:01:00+00:00"
    assert artifact_path == writer.paths.artifacts_dir / "summary" / "result.json"
    assert read_json(artifact_path) == {"ok": True}

    metric_lines = writer.paths.metrics_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(metric_lines) == 1
    assert json.loads(metric_lines[0]) == {
        "name": "cache_hit_rate",
        "split": "synthetic",
        "step": 0,
        "value": 0.5,
    }


def test_run_artifact_writer_rejects_escaping_artifact_paths(tmp_path: Path) -> None:
    writer = RunArtifactWriter(
        run_root=tmp_path,
        experiment="exp",
        config={},
        run_id="run",
        created_utc="2026-09-23T10:00:00+00:00",
    )
    writer.start()

    with pytest.raises(ValueError, match="relative"):
        writer.write_artifact_json("../escape.json", {})
