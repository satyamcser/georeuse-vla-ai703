import numpy as np
import pytest

from georeuse.experiments.vla_cache_geometry_join import (
    join_post_attention_tokens_with_geometry,
    patch_ids_from_token_ids,
)
from georeuse.geometry import TokenCorrespondence
from georeuse.transport import TransportAction


def make_correspondence() -> TokenCorrespondence:
    return TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.array(
            [[0.5, 0.5], [2.5, 0.5], [np.nan, np.nan], [3.5, 0.5]],
            dtype=np.float64,
        ),
        world_points_m=np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [np.nan, np.nan, np.nan],
                [3.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )


def test_patch_ids_from_token_ids_applies_stream_offset() -> None:
    assert patch_ids_from_token_ids(token_ids=[257, 260], token_offset=257) == (0, 3)


def test_patch_ids_from_token_ids_rejects_wrong_stream_ids() -> None:
    with pytest.raises(ValueError, match="outside this visual stream"):
        patch_ids_from_token_ids(token_ids=[256], token_offset=257)


def test_join_post_attention_tokens_with_geometry_scores_candidates() -> None:
    joined = join_post_attention_tokens_with_geometry(
        stream="primary",
        remaining_token_ids=[1, 2, 3],
        token_offset=1,
        correspondence=make_correspondence(),
    )

    assert joined.candidate_patch_ids == (0, 1, 2)
    assert joined.summary.post_attention_candidate_count == 3
    assert joined.summary.same_token_reuse_count == 1
    assert joined.summary.transported_token_count == 1
    assert joined.summary.recompute_count == 1
    assert joined.summary.reuse_rate == pytest.approx(2 / 3)
    assert [decision.action for decision in joined.plan.decisions] == [
        TransportAction.SAME_TOKEN_REUSE,
        TransportAction.TRANSPORT,
        TransportAction.RECOMPUTE,
    ]


def test_join_post_attention_tokens_can_disable_transport() -> None:
    joined = join_post_attention_tokens_with_geometry(
        stream="primary",
        remaining_token_ids=[1, 2],
        token_offset=1,
        correspondence=make_correspondence(),
        allow_transport=False,
    )

    assert joined.summary.same_token_reuse_count == 1
    assert joined.summary.transported_token_count == 0
    assert joined.summary.recompute_count == 1
