import json

import pytest

from analysis.stage1_optimization_progress import report_row


def fixture_payload():
    return {
        "complete": True, "cases": [{}] * 12, "matched_task_seed_pairs": [{}] * 12,
        "gpu_uuid": "test-gpu", "profile_trace_mode": "production",
        "aggregate": {
            condition: {
                "episodes": 24, "successes": 24,
                "all_query_timing": {"queries": 312},
                "warmed_query_timing": {"queries": 258, "mean_ms": latency},
            }
            for condition, latency in (("official", 200.0), ("georeuse", 203.0))
        },
        "matched_mean_delta_ms": 2.0, "seed_cluster_bootstrap_95pct_ms": [1.0, 3.0],
    }


def write_payload(tmp_path, payload):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(payload))
    return path


def test_progress_preserves_matched_mean_not_query_mean_difference(tmp_path):
    row = report_row(write_payload(tmp_path, fixture_payload()), "test")
    assert row["matched_overhead_ms"] == 2.0
    assert row["warmed_mean_ms"] == {"official": 200.0, "georeuse": 203.0}


def test_progress_keeps_unfavorable_quality_results(tmp_path):
    payload = fixture_payload()
    payload["aggregate"]["georeuse"]["successes"] = 0
    assert report_row(write_payload(tmp_path, payload), "test")["successes"]["georeuse"] == 0


def test_progress_supports_legacy_instrumented_reports(tmp_path):
    payload = fixture_payload()
    del payload["profile_trace_mode"]
    assert report_row(write_payload(tmp_path, payload), "test")["trace_mode"] == "instrumented"


@pytest.mark.parametrize("kind", ["incomplete", "warmup", "nonfinite", "interval"])
def test_progress_rejects_invalid_protocol_or_summary(tmp_path, kind):
    payload = fixture_payload()
    if kind == "incomplete":
        payload["complete"] = False
    elif kind == "warmup":
        payload["aggregate"]["official"]["warmed_query_timing"]["queries"] = 257
    elif kind == "nonfinite":
        payload["matched_mean_delta_ms"] = float("nan")
    else:
        payload["seed_cluster_bootstrap_95pct_ms"] = [3.0, 1.0]
    with pytest.raises(ValueError):
        report_row(write_payload(tmp_path, payload), "test")
