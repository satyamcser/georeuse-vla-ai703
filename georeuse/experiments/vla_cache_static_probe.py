"""Direct VLA-Cache static-patch probes on calibrated camera-motion pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from georeuse.geometry import TokenCorrespondence


@dataclass(frozen=True)
class StaticPatchProbeSummary:
    """How official VLA-Cache static patch IDs align with geometry."""

    source_token_count: int
    selected_static_count: int
    selected_static_rate: float
    geometry_valid_count: int
    same_token_valid_count: int
    moved_token_valid_count: int
    selected_geometry_valid_count: int
    selected_same_token_valid_count: int
    selected_moved_token_count: int
    selected_invalid_count: int
    selected_same_token_precision: float
    selected_moved_or_invalid_rate: float
    same_token_recall: float
    moved_token_miss_rate: float


def summarize_static_patch_alignment(
    *,
    selected_static_patches: list[int] | tuple[int, ...],
    correspondence: TokenCorrespondence,
) -> StaticPatchProbeSummary:
    """Score VLA-Cache same-position static patches against geometry correspondence."""

    source_tokens = np.asarray(correspondence.source_token_indices, dtype=np.int64)
    target_tokens = np.asarray(correspondence.target_token_indices, dtype=np.int64)
    valid_mask = np.asarray(correspondence.valid_mask, dtype=np.bool_)
    source_count = int(source_tokens.shape[0])
    selected = {int(token) for token in selected_static_patches}
    if any(token < 0 or token >= source_count for token in selected):
        raise ValueError("selected_static_patches contains an out-of-range token")

    same_valid_mask = valid_mask & (source_tokens == target_tokens)
    moved_valid_mask = valid_mask & (source_tokens != target_tokens)
    geometry_valid_count = int(np.count_nonzero(valid_mask))
    same_token_valid_count = int(np.count_nonzero(same_valid_mask))
    moved_token_valid_count = int(np.count_nonzero(moved_valid_mask))

    selected_count = len(selected)
    selected_geometry_valid_count = 0
    selected_same_token_valid_count = 0
    selected_moved_token_count = 0
    selected_invalid_count = 0
    for token in selected:
        if not valid_mask[token]:
            selected_invalid_count += 1
        elif source_tokens[token] == target_tokens[token]:
            selected_same_token_valid_count += 1
            selected_geometry_valid_count += 1
        else:
            selected_moved_token_count += 1
            selected_geometry_valid_count += 1

    selected_bad_count = selected_moved_token_count + selected_invalid_count
    return StaticPatchProbeSummary(
        source_token_count=source_count,
        selected_static_count=selected_count,
        selected_static_rate=selected_count / source_count if source_count else 0.0,
        geometry_valid_count=geometry_valid_count,
        same_token_valid_count=same_token_valid_count,
        moved_token_valid_count=moved_token_valid_count,
        selected_geometry_valid_count=selected_geometry_valid_count,
        selected_same_token_valid_count=selected_same_token_valid_count,
        selected_moved_token_count=selected_moved_token_count,
        selected_invalid_count=selected_invalid_count,
        selected_same_token_precision=(
            selected_same_token_valid_count / selected_count if selected_count else 0.0
        ),
        selected_moved_or_invalid_rate=(
            selected_bad_count / selected_count if selected_count else 0.0
        ),
        same_token_recall=(
            selected_same_token_valid_count / same_token_valid_count
            if same_token_valid_count
            else 0.0
        ),
        moved_token_miss_rate=1.0 if moved_token_valid_count else 0.0,
    )
