import json

import pytest

from georeuse.experiments.vla_cache_attention_probe import (
    JsonlSelectionTraceWriter,
    summarize_task_relevant_selection,
)


def test_summarize_task_relevant_selection_matches_vla_cache_semantics() -> None:
    summary = summarize_task_relevant_selection(
        stream="primary",
        static_patch_ids=[1, 2, 3, 4],
        top_attention_patch_ids=[3, 4, 9],
        token_offset=1,
        patch_count=16,
    )

    assert summary.static_patch_count == 4
    assert summary.top_attention_count == 3
    assert summary.overlap_count == 2
    assert summary.top_attention_patch_ids == (3, 4, 9)
    assert summary.remaining_patch_ids == (1, 2)
    assert summary.remaining_token_ids == (2, 3)
    assert summary.remaining_over_static_rate == pytest.approx(0.5)
    assert summary.overlap_over_static_rate == pytest.approx(0.5)


def test_summarize_task_relevant_selection_rejects_out_of_range_patch() -> None:
    with pytest.raises(ValueError, match="patch ids"):
        summarize_task_relevant_selection(
            stream="primary",
            static_patch_ids=[16],
            top_attention_patch_ids=[],
            token_offset=1,
            patch_count=16,
        )


def test_jsonl_selection_trace_writer_appends_records(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    writer = JsonlSelectionTraceWriter(trace_path)

    writer.append(
        stream="wrist",
        static_patch_ids=[2, 4],
        top_attention_patch_ids=[4, 6],
        token_offset=257,
        extra={"top_k": 2},
    )

    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    assert payload["call_index"] == 0
    assert payload["summary"]["stream"] == "wrist"
    assert payload["summary"]["top_attention_patch_ids"] == [4, 6]
    assert payload["summary"]["remaining_patch_ids"] == [2]
    assert payload["summary"]["remaining_token_ids"] == [259]
    assert payload["extra"]["top_k"] == 2
