import json

import numpy as np
import pytest

from analysis.stage1_geometry_candidate_opportunity import (
    audit_record,
    build_report,
    load_correspondence,
)
from georeuse.geometry import TokenCorrespondence
from georeuse.transport import build_georeuse_transport_plan


def fixture(targets=(0, 1, 2, 3), candidates=(0,), attention=()):
    corr = TokenCorrespondence(
        np.arange(4),
        np.array(targets),
        np.zeros((4, 2)),
        np.zeros((4, 2)),
        np.ones((4, 3)),
        np.array([t >= 0 for t in targets]),
    )
    plan = build_georeuse_transport_plan(corr, candidate_source_tokens=candidates)
    record = {
        "query_index": 1,
        "stream": "wrist",
        "status": "ok",
        "candidate_patch_ids_raw": list(candidates),
        "selection_summary": {
            "remaining_patch_ids": [3 - p for p in candidates],
            "top_attention_patch_ids": [3 - p for p in attention],
            "remaining_patch_count": len(candidates),
            "top_attention_count": len(attention),
        },
        "geometry_join_summary": {
            k: getattr(plan, k)
            for k in (
                "same_token_reuse_count",
                "transported_token_count",
                "recompute_count",
                "collision_recompute_count",
            )
        },
    }
    return record, corr


def test_rotation_and_nonstatic_opportunities():
    record, corr = fixture(attention=(3,))
    result = audit_record(record, corr)
    assert result["nonstatic_source_ids_raw"] == [1, 2]
    assert result["target_gain_ids_raw"] == [1, 2]
    assert result["all_source_eligible_targets"] == 3


def test_expansion_can_lose_previously_reusable_collision_target():
    record, corr = fixture(targets=(0, 0, 2, -1))
    result = audit_record(record, corr)
    assert result["target_loss_ids_raw"] == [0]
    assert result["target_gain_ids_raw"] == [2]
    assert result["net_eligible_target_change"] == 0
    assert result["all_source_collision_recompute"] == 2


def test_attention_origins_distinct_from_nonstatic_and_moved():
    record, corr = fixture(targets=(0, 2, 3, 1), attention=(3,))
    result = audit_record(record, corr)
    assert result["additional_nonstatic_origins"] == 1
    assert result["additional_nonstatic_moved_origins"] == 1
    assert result["additional_attention_excluded_origins"] == 1
    assert result["source_attention_excluded_eligible_targets"] == 2
    assert result["source_attention_excluded_pairs_raw"] == [[0, 0], [1, 2]]


def test_source_attention_pool_changes_collisions_before_target_filter():
    record, corr = fixture(targets=(0, 1, 0, 3), candidates=(0,), attention=(2,))
    result = audit_record(record, corr)
    assert result["all_source_eligible_targets"] == 2
    assert result["source_attention_excluded_eligible_targets"] == 3
    assert result["target_losses_from_expansion"] == 1
    assert result["source_attention_excluded_losses"] == 0
    assert result["additional_attention_excluded_origins"] == 0


def test_incomplete_diagnostic_is_not_reported_as_complete(tmp_path):
    (tmp_path / "exit_code.txt").write_text("3\n")
    with pytest.raises(ValueError, match="successfully"):
        build_report(tmp_path)


@pytest.mark.parametrize("damage", ["orientation", "summary", "range", "attention"])
def test_corrupt_or_incomplete_records_fail_closed(damage):
    record, corr = fixture()
    if damage == "orientation":
        record["candidate_patch_ids_raw"] = [3]
    elif damage == "summary":
        record["geometry_join_summary"]["same_token_reuse_count"] = 99
    elif damage == "range":
        record["selection_summary"]["remaining_patch_ids"] = [4]
    else:
        del record["selection_summary"]["top_attention_patch_ids"]
    with pytest.raises((ValueError, KeyError)):
        audit_record(record, corr)


def test_duplicate_query_stream_cannot_use_overwritten_correspondence(tmp_path):
    record, _ = fixture()
    trace = tmp_path / "vla_cache_same_frame_geometry_trace.jsonl"
    trace.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
    payload = {
        "source_token_indices": [0, 1, 2, 3],
        "target_token_indices": [0, 1, 2, 3],
        "valid_mask": [True] * 4,
        "valid_source_token_indices": [0, 1, 2, 3],
        "valid_target_pixels": [[0, 0]] * 4,
        "valid_world_points_m": [[0, 0, 1]] * 4,
    }
    (tmp_path / "geometry_correspondence_query_0001_wrist.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="ambiguous"):
        build_report(tmp_path)


def test_loader_checks_valid_index_alignment(tmp_path):
    path = tmp_path / "correspondence.json"
    path.write_text(
        json.dumps(
            {
                "source_token_indices": [0],
                "target_token_indices": [0],
                "valid_mask": [True],
                "valid_source_token_indices": [],
            }
        )
    )
    with pytest.raises(ValueError, match="disagree"):
        load_correspondence(path)
