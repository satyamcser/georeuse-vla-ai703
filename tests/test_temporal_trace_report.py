from copy import deepcopy

import pytest

from analysis.stage1_temporal_trace_report import build_report, summarize_rows


def rows(corrected=False):
    first = {"succeeded": True, "returned_cache": True, "has_cache": False,
             "query_index": 0, "episode_index": 0, "current_images": ["raw0p", "raw0w"],
             "prepared_calls": [["prep0p", "prep0w"], ["prep0p", "prep0w"]],
             "model_pixel_tensor": {"sha256": "tensor0"}, "static_calls": []}
    previous = first["prepared_calls"][0] if corrected else ["prep1p", "prep1w"]
    second = {"succeeded": True, "returned_cache": True, "has_cache": True,
              "query_index": 1, "episode_index": 0, "current_images": ["raw1p", "raw1w"],
              "prepared_calls": [["prep1p", "prep1w"], previous],
              "model_pixel_tensor": {"sha256": "tensor1"}, "cache_identity_matches": True,
              "cache_epoch_images": first["current_images"],
              "cache_epoch_prepared_images": first["prepared_calls"][0],
              "cache_epoch_pixel_tensor": first["model_pixel_tensor"],
              "static_calls": [{"current": f"prep1{stream}", "previous": previous[index],
                                "identical": not corrected}
                               for index, stream in enumerate(("p", "w"))]}
    return [first, second]


@pytest.mark.parametrize("corrected", [False, True])
def test_trace_distinguishes_protocols(corrected):
    result = summarize_rows(rows(corrected))
    assert result["cached_queries"] == 1
    assert result["cached_camera_samples"] == 2
    assert result["current_as_previous_samples"] == (0 if corrected else 2)
    assert result["previous_differs_from_cache_epoch_samples"] == (0 if corrected else 2)
    assert result["model_tensor_changed_from_previous_query"] == 1


@pytest.mark.parametrize("key,value", [
    ("query_index", 3), ("cache_identity_matches", False),
    ("cache_epoch_prepared_images", ["wrong", "wrong"]), ("model_pixel_tensor", None),
    ("succeeded", False), ("prepared_calls", []),
])
def test_trace_rejects_incomplete_or_corrupt_records(key, value):
    sample = deepcopy(rows())
    sample[1][key] = value
    with pytest.raises(ValueError):
        summarize_rows(sample)


def test_partial_batch_must_be_explicit(tmp_path):
    (tmp_path / "exit_code.txt").write_text("3\n")
    (tmp_path / "temporal_protocol.txt").write_text("faithful-upstream\n")
    with pytest.raises(ValueError, match="not completed"):
        build_report(tmp_path)
    report = build_report(tmp_path, allow_partial=True)
    assert report["complete"] is False
    assert report["exit_code"] == 3
    assert report["cases"] == []
    assert [case["label"] for case in report["deferred_cases"]] == ["official", "georeuse"]
