"""Instrumentation helpers for VLA-Cache attention-filtered token selection."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskRelevantSelectionSummary:
    """Set-level summary of one VLA-Cache task-relevant filtering call."""

    stream: str
    token_offset: int
    static_patch_count: int
    top_attention_count: int
    overlap_count: int
    remaining_patch_count: int
    static_patch_rate: float
    attention_top_rate: float
    overlap_over_static_rate: float
    remaining_over_static_rate: float
    top_attention_patch_ids: tuple[int, ...]
    remaining_patch_ids: tuple[int, ...]
    remaining_token_ids: tuple[int, ...]


class JsonlSelectionTraceWriter:
    """Append-only JSONL trace for attention-filtered VLA-Cache selections."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._call_index = 0

    def append(
        self,
        *,
        stream: str,
        static_patch_ids: Iterable[int],
        top_attention_patch_ids: Iterable[int],
        token_offset: int,
        extra: dict[str, object] | None = None,
    ) -> TaskRelevantSelectionSummary:
        summary = summarize_task_relevant_selection(
            stream=stream,
            static_patch_ids=static_patch_ids,
            top_attention_patch_ids=top_attention_patch_ids,
            token_offset=token_offset,
        )
        payload = {
            "call_index": self._call_index,
            "summary": asdict(summary),
        }
        if extra:
            payload["extra"] = extra
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
        self._call_index += 1
        return summary


def summarize_task_relevant_selection(
    *,
    stream: str,
    static_patch_ids: Iterable[int],
    top_attention_patch_ids: Iterable[int],
    token_offset: int,
    patch_count: int = 256,
) -> TaskRelevantSelectionSummary:
    """Summarize VLA-Cache static-minus-attention filtering semantics."""

    if patch_count <= 0:
        raise ValueError("patch_count must be positive")
    if token_offset < 0:
        raise ValueError("token_offset must be non-negative")
    static_patches = _unique_sorted(static_patch_ids, patch_count)
    top_attention_patches = _unique_sorted(top_attention_patch_ids, patch_count)
    static_set = set(static_patches)
    attention_set = set(top_attention_patches)
    overlap = static_set & attention_set
    remaining = tuple(sorted(static_set - attention_set))
    remaining_tokens = tuple(token + token_offset for token in remaining)
    static_count = len(static_patches)
    top_count = len(top_attention_patches)
    overlap_count = len(overlap)
    remaining_count = len(remaining)
    return TaskRelevantSelectionSummary(
        stream=stream,
        token_offset=token_offset,
        static_patch_count=static_count,
        top_attention_count=top_count,
        overlap_count=overlap_count,
        remaining_patch_count=remaining_count,
        static_patch_rate=static_count / patch_count,
        attention_top_rate=top_count / patch_count,
        overlap_over_static_rate=overlap_count / static_count if static_count else 0.0,
        remaining_over_static_rate=remaining_count / static_count if static_count else 0.0,
        top_attention_patch_ids=top_attention_patches,
        remaining_patch_ids=remaining,
        remaining_token_ids=remaining_tokens,
    )


def _unique_sorted(values: Iterable[int], patch_count: int) -> tuple[int, ...]:
    result = tuple(sorted({int(value) for value in values}))
    if any(value < 0 or value >= patch_count for value in result):
        raise ValueError("patch ids must be in [0, patch_count)")
    return result
