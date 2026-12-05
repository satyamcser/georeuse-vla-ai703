import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from georeuse.cache import CacheTokenMove, CacheTransportSummary
from georeuse.experiments.libero_correspondence import summarize_token_correspondence
from georeuse.experiments.vla_cache_attention_probe import summarize_task_relevant_selection
from georeuse.experiments.vla_cache_rollout_geometry import (
    SameFrameGeometryTracer,
    _as_mapping,
    _rotate_patch_id_180,
    _vla_patch_ids_to_raw_token_ids,
)
from georeuse.geometry import TokenCorrespondence
from georeuse.policy import WristRiskConfig, WristRiskPolicy
from georeuse.types import CameraIntrinsics, ObservationFrame, SE3Transform


def _frames(epoch: int) -> dict[str, ObservationFrame]:
    return {
        stream: ObservationFrame(
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            depth_m=np.full((4, 4), 0.5),
            intrinsics=CameraIntrinsics(width=4, height=4, fx=4, fy=4, cx=2, cy=2),
            world_from_camera=SE3Transform(np.eye(3), np.array([0.01 * epoch, 0, 0])),
            timestamp_s=float(epoch),
        )
        for stream in ("primary", "wrist")
    }


@pytest.mark.parametrize("trace", ["none", "summary"])
def test_defer_keeps_frame_epoch_across_unselected_query_and_reset(
    tmp_path: Path, monkeypatch, trace: str
) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl", token_grid_rows=2, token_grid_cols=2,
        geometry_trace_detail=trace, defer_correspondence=True,
    )
    captures = iter(_frames(epoch) for epoch in range(4))
    monkeypatch.setattr(tracer, "_capture_current_frames", lambda: next(captures))
    compute = tracer._compute_correspondence
    epochs = []

    def record(stream, previous, current, grid):
        epochs.append((stream, previous.timestamp_s, current.timestamp_s))
        compute(stream, previous, current, grid)

    monkeypatch.setattr(tracer, "_compute_correspondence", record)
    tracer.set_env(object(), camera_height=4, camera_width=4)
    for _ in range(2):
        tracer.before_get_action()
        tracer.after_get_action()
    tracer.before_get_action()
    selection = {"stream": "primary", "token_offset": 1, "remaining_patch_ids": [0, 1, 2]}
    assert tracer.kv_transport_target_filtered_token_ids(selection) is not None
    assert tracer.kv_transport_token_moves(selection) == tracer.drain_pending_kv_moves()
    if trace == "none":
        assert epochs == [("primary", 1, 2)]
    else:
        assert epochs == [("primary", 0, 1), ("wrist", 0, 1),
                          ("primary", 1, 2), ("wrist", 1, 2)]
    tracer.set_env(object(), camera_height=4, camera_width=4)
    tracer.before_get_action()
    assert tracer.kv_transport_target_filtered_token_ids(selection) is None
    assert len(epochs) == (1 if trace == "none" else 4)


def test_deferred_geometry_failure_rethrows_and_preserves_previous_frames(tmp_path, monkeypatch):
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl", geometry_trace_detail="none",
        defer_correspondence=True,
    )
    previous, current = _frames(0), _frames(1)
    captures = iter((previous, current))
    monkeypatch.setattr(tracer, "_capture_current_frames", lambda: next(captures))
    tracer.set_env(object(), camera_height=4, camera_width=4)
    tracer.before_get_action()
    tracer.after_get_action()
    tracer.before_get_action()
    failure = ValueError("bad geometry")

    def fail(*args):
        raise failure

    monkeypatch.setattr(tracer, "_compute_correspondence", fail)
    with pytest.raises(ValueError) as raised:
        tracer.kv_transport_target_filtered_token_ids(
            {"stream": "primary", "token_offset": 1, "remaining_patch_ids": [0]}
        )
    assert raised.value is failure
    assert tracer._previous_frames is previous
    assert not tracer._pending_frame_pairs and not tracer.drain_pending_kv_moves()


def test_deferred_cache_reset_and_action_abort_keep_only_committed_frames(tmp_path, monkeypatch):
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl", geometry_trace_detail="none",
        defer_correspondence=True,
    )
    first, failed, retried, fail_after_reset = (_frames(epoch) for epoch in range(4))
    captures = iter((first, failed, retried, fail_after_reset))
    monkeypatch.setattr(tracer, "_capture_current_frames", lambda: next(captures))
    tracer.set_env(object(), camera_height=4, camera_width=4)
    tracer.before_get_action(reset_history=True)
    tracer.after_get_action()
    tracer.before_get_action()
    tracer.abort_deferred_query()
    assert tracer._previous_frames is first
    tracer.before_get_action()
    assert tracer._pending_frame_pairs["primary"][:2] == (first["primary"], retried["primary"])
    tracer.after_get_action()
    tracer.before_get_action(reset_history=True)
    assert not tracer._pending_frame_pairs
    tracer.abort_deferred_query()
    assert not tracer._previous_frames
    assert not tracer.drain_pending_kv_moves()


@pytest.mark.parametrize("stream", ["primary", "wrist"])
@pytest.mark.parametrize("max_transport_rate", [0.0, 1.0])
def test_immutable_selection_mapping_preserves_risk_and_kv_moves(
    tmp_path, stream, max_transport_rate
) -> None:
    summary = summarize_task_relevant_selection(
        stream=stream, static_patch_ids=range(4), top_attention_patch_ids=[0],
        token_offset=1, patch_count=4,
    )
    mapping = _as_mapping(summary)
    assert mapping == asdict(summary)
    assert mapping["remaining_patch_ids"] is summary.remaining_patch_ids
    correspondence = TokenCorrespondence(
        source_token_indices=np.arange(4, dtype=np.int64),
        target_token_indices=np.array([0, 2, 1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2)), target_pixels=np.zeros((4, 2)),
        world_points_m=np.zeros((4, 3)), valid_mask=np.ones(4, dtype=np.bool_),
    )
    policy = WristRiskPolicy(WristRiskConfig(max_transport_rate=max_transport_rate))
    outcomes = []
    for value in (summary, asdict(summary)):
        tracer = SameFrameGeometryTracer(
            trace_path=tmp_path / "trace.jsonl", token_grid_rows=2, token_grid_cols=2,
        )
        tracer._current_correspondences[stream] = correspondence
        tracer._current_correspondence_summaries[stream] = summarize_token_correspondence(
            correspondence
        )
        tokens = tracer.risk_aware_kv_transport_target_filtered_token_ids(value, policy)
        outcomes.append((tokens, tracer.drain_pending_kv_moves(),
                         tracer._pending_wrist_risk_decisions[stream]))
    assert outcomes[0] == outcomes[1]


def test_rotate_patch_id_180_maps_vla_patch_to_raw_patch() -> None:
    assert _rotate_patch_id_180(0, rows=16, cols=16) == 255
    assert _rotate_patch_id_180(255, rows=16, cols=16) == 0
    assert _rotate_patch_id_180(17, rows=16, cols=16) == 238


def test_vla_patch_ids_to_raw_token_ids_preserves_stream_offset() -> None:
    assert _vla_patch_ids_to_raw_token_ids(
        [0, 255],
        token_offset=257,
        rows=16,
        cols=16,
    ) == [512, 257]


def test_same_token_filter_returns_original_vla_token_ids(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "trace.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
    )
    tracer._current_correspondences["primary"] = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    summary = {
        "stream": "primary",
        "token_offset": 1,
        # VLA patch ids are rotated 180 degrees before geometry joining.
        # Raw patches: 0 same-token, 1 moved, 2 invalid, 3 same-token.
        "remaining_patch_ids": [3, 2, 1, 0],
    }

    assert tracer.same_token_filtered_token_ids(summary) == [4, 1]


def test_transport_target_filter_returns_current_target_vla_token_ids(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "trace.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
    )
    tracer._current_correspondences["primary"] = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    summary = {
        "stream": "primary",
        "token_offset": 1,
        # VLA patches [3, 2, 1, 0] rotate to raw patches [0, 1, 2, 3].
        # Raw patch 1 transports to raw patch 2, which rotates back to VLA patch 1.
        "remaining_patch_ids": [3, 2, 1, 0],
        "top_attention_patch_ids": [],
    }

    assert tracer.transport_target_filtered_token_ids(summary) == [1, 2, 4]


def test_transport_target_filter_preserves_attention_critical_targets(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "trace.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
    )
    tracer._current_correspondences["primary"] = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    summary = {
        "stream": "primary",
        "token_offset": 1,
        "remaining_patch_ids": [3, 2, 1, 0],
        "top_attention_patch_ids": [1],
    }

    assert tracer.transport_target_filtered_token_ids(summary) == [1, 4]


def test_kv_transport_moves_return_source_to_current_target_token_ids(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "trace.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
    )
    tracer._current_correspondences["primary"] = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    summary = {
        "stream": "primary",
        "token_offset": 1,
        "remaining_patch_ids": [3, 2, 1, 0],
        "top_attention_patch_ids": [],
    }

    moves = tracer.kv_transport_token_moves(summary)

    assert [(move.source_token_id, move.target_token_id) for move in moves] == [
        # Raw source 1 rotates to VLA patch 2; raw target 2 rotates to VLA patch 1.
        # Add token offset 1.
        (3, 2),
    ]


def test_kv_transport_target_filter_stages_and_drains_moves(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "trace.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
    )
    tracer._current_correspondences["primary"] = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    summary = {
        "stream": "primary",
        "token_offset": 1,
        "remaining_patch_ids": [3, 2, 1, 0],
        "top_attention_patch_ids": [],
    }

    assert tracer.kv_transport_target_filtered_token_ids(summary) == [1, 2, 4]
    drained_moves = tracer.drain_pending_kv_moves()
    assert [(move.source_token_id, move.target_token_id) for move in drained_moves] == [(3, 2)]
    assert tracer.drain_pending_kv_moves() == []


def test_risk_aware_transport_filter_falls_back_for_risky_wrist(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "trace.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
    )
    tracer._current_correspondences["wrist"] = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, 3, 1], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, True, True], dtype=np.bool_),
    )
    summary = {
        "stream": "wrist",
        "token_offset": 257,
        "remaining_patch_ids": [3, 2, 1, 0],
        "top_attention_patch_ids": [],
    }
    policy = WristRiskPolicy(WristRiskConfig(max_reuse_rate=0.5))

    assert tracer.risk_aware_transport_target_filtered_token_ids(summary, policy) is None
    decision = tracer._pending_wrist_risk_decisions["wrist"]
    assert not decision.use_georeuse
    assert "reuse_rate" in decision.reason


def test_risk_aware_kv_filter_stages_moves_when_wrist_is_safe(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "trace.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
    )
    tracer._current_correspondences["wrist"] = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    summary = {
        "stream": "wrist",
        "token_offset": 257,
        "remaining_patch_ids": [3, 2, 1, 0],
        "top_attention_patch_ids": [],
    }
    policy = WristRiskPolicy(WristRiskConfig(max_reuse_rate=1.0))

    assert tracer.risk_aware_kv_transport_target_filtered_token_ids(summary, policy) == [
        257,
        258,
        260,
    ]
    drained = [
        (move.source_token_id, move.target_token_id)
        for move in tracer.drain_pending_kv_moves()
    ]
    assert drained == [
        (259, 258),
    ]


def test_kv_transport_trace_can_write_summary_only(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl",
        kv_trace_full_moves=False,
    )

    tracer.write_kv_transport_record(
        moves=[CacheTokenMove(source_token_id=3, target_token_id=2)],
        transport_summary=CacheTransportSummary(
            requested_move_count=1,
            applied_move_count=1,
            layer_count=32,
            sequence_length=605,
        ),
    )

    payload = json.loads((tmp_path / "vla_cache_kv_transport_trace.jsonl").read_text())
    assert payload["move_count"] == 1
    assert payload["transport_summary"]["applied_move_count"] == 1
    assert "moves" not in payload


def test_kv_transport_trace_can_be_disabled(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl",
        kv_trace_enabled=False,
    )

    tracer.write_kv_transport_record(
        moves=[CacheTokenMove(source_token_id=3, target_token_id=2)],
        transport_summary=CacheTransportSummary(
            requested_move_count=1,
            applied_move_count=1,
            layer_count=32,
            sequence_length=605,
        ),
    )

    assert not (tmp_path / "vla_cache_kv_transport_trace.jsonl").exists()


def test_geometry_trace_summary_omits_large_token_payloads(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
        geometry_trace_detail="summary",
    )
    correspondence = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    tracer._current_correspondences["primary"] = correspondence
    tracer._current_correspondence_summaries["primary"] = summarize_token_correspondence(
        correspondence
    )
    tracer.on_selection(
        {
            "stream": "primary",
            "token_offset": 1,
            "remaining_patch_ids": [3, 2, 1, 0],
            "remaining_token_ids": [4, 3, 2, 1],
            "top_attention_patch_ids": [1],
            "remaining_patch_count": 4,
        }
    )

    tracer.after_get_action()

    payload = json.loads((tmp_path / "geometry.jsonl").read_text())
    assert payload["status"] == "ok"
    assert payload["selection_summary"] == {
        "stream": "primary",
        "token_offset": 1,
        "remaining_patch_count": 4,
    }
    assert "candidate_patch_ids_raw" not in payload


def test_geometry_trace_none_skips_record_writes(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl",
        geometry_trace_detail="none",
    )
    tracer.on_selection({"stream": "primary"})

    tracer.after_get_action()

    assert not (tmp_path / "geometry.jsonl").exists()


def test_geometry_timing_trace_records_low_overhead_profile(tmp_path) -> None:
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / "geometry.jsonl",
        token_grid_rows=2,
        token_grid_cols=2,
        geometry_trace_detail="none",
        timing_trace_detail="summary",
    )
    correspondence = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.zeros((4, 2), dtype=np.float64),
        world_points_m=np.zeros((4, 3), dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )
    tracer._query_index = 4
    tracer._current_correspondences["wrist"] = correspondence
    tracer._current_correspondence_summaries["wrist"] = summarize_token_correspondence(
        correspondence
    )
    summary = {
        "stream": "wrist",
        "token_offset": 257,
        "remaining_patch_ids": [3, 2, 1, 0],
        "top_attention_patch_ids": [],
    }
    policy = WristRiskPolicy(WristRiskConfig(max_reuse_rate=1.0))

    tracer.on_selection(summary)
    assert tracer.risk_aware_kv_transport_target_filtered_token_ids(summary, policy) == [
        257,
        258,
        260,
    ]
    tracer.record_model_action_ms(12.5)
    tracer.after_get_action()

    timing_path = tmp_path / "vla_cache_geometry_timing_trace.jsonl"
    payload = json.loads(timing_path.read_text())
    assert payload["query_index"] == 4
    assert payload["timing_ms"]["model_action_ms"] == 12.5
    assert payload["timing_ms"]["geometry_join_ms"] >= 0.0
    assert payload["timing_ms"]["wrist_risk_decision_ms"] >= 0.0
    assert payload["timing_ms"]["kv_move_staging_ms"] >= 0.0
    assert payload["counts"]["selection_count"] == 1
    assert payload["counts"]["geometry_join_calls"] == 1
    assert payload["counts"]["geometry_join_cache_hits"] >= 1
    assert payload["counts"]["kv_move_staging_moves"] == 1
    assert not (tmp_path / "geometry.jsonl").exists()
