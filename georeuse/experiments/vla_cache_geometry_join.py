"""Join VLA-Cache attention-filtered token IDs with GeoReuse geometry plans."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from georeuse.geometry import TokenCorrespondence
from georeuse.transport import GeoReuseTransportPlan, build_georeuse_transport_plan


@dataclass(frozen=True)
class PostAttentionGeometryJoinSummary:
    """Aggregate for post-attention VLA-Cache candidates scored by geometry."""

    stream: str
    token_offset: int
    source_token_count: int
    post_attention_candidate_count: int
    same_token_reuse_count: int
    transported_token_count: int
    recompute_count: int
    collision_recompute_count: int
    reuse_rate: float
    transport_rate: float
    recompute_rate: float


@dataclass(frozen=True)
class PostAttentionGeometryJoin:
    """Full join result for one stream and cached-query point."""

    summary: PostAttentionGeometryJoinSummary
    plan: GeoReuseTransportPlan
    candidate_patch_ids: tuple[int, ...]


def join_post_attention_tokens_with_geometry(
    *,
    stream: str,
    remaining_token_ids: Iterable[int],
    token_offset: int,
    correspondence: TokenCorrespondence,
    allow_transport: bool = True,
    drop_target_collisions: bool = True,
) -> PostAttentionGeometryJoin:
    """Score official post-attention VLA-Cache candidates against geometry."""

    candidate_patch_ids = patch_ids_from_token_ids(
        token_ids=remaining_token_ids,
        token_offset=token_offset,
        patch_count=int(correspondence.source_token_indices.shape[0]),
    )
    plan = build_georeuse_transport_plan(
        correspondence,
        candidate_source_tokens=candidate_patch_ids,
        allow_transport=allow_transport,
        drop_target_collisions=drop_target_collisions,
    )
    summary = PostAttentionGeometryJoinSummary(
        stream=stream,
        token_offset=token_offset,
        source_token_count=plan.source_token_count,
        post_attention_candidate_count=plan.candidate_count,
        same_token_reuse_count=plan.same_token_reuse_count,
        transported_token_count=plan.transported_token_count,
        recompute_count=plan.recompute_count,
        collision_recompute_count=plan.collision_recompute_count,
        reuse_rate=plan.reuse_rate,
        transport_rate=plan.transport_rate,
        recompute_rate=plan.recompute_rate,
    )
    return PostAttentionGeometryJoin(
        summary=summary,
        plan=plan,
        candidate_patch_ids=candidate_patch_ids,
    )


def patch_ids_from_token_ids(
    *,
    token_ids: Iterable[int],
    token_offset: int,
    patch_count: int = 256,
) -> tuple[int, ...]:
    """Convert VLA-Cache global visual token ids to stream-local patch ids."""

    if token_offset < 0:
        raise ValueError("token_offset must be non-negative")
    if patch_count <= 0:
        raise ValueError("patch_count must be positive")
    patch_ids = tuple(dict.fromkeys(int(token_id) - token_offset for token_id in token_ids))
    if any(patch_id < 0 or patch_id >= patch_count for patch_id in patch_ids):
        raise ValueError("remaining_token_ids contains ids outside this visual stream")
    return patch_ids
