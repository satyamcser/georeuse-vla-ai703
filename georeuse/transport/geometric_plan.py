"""Geometry-aware token reuse and transport planning.

Stage 1 starts here: convert calibrated token correspondence into an explicit
plan that a VLA cache adapter can use before it touches model internals.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from math import isfinite

import numpy as np

from georeuse.geometry import TokenCorrespondence


class TransportAction(str, Enum):
    """Action to take for one source-token cache entry."""

    SAME_TOKEN_REUSE = "same_token_reuse"
    TRANSPORT = "transport"
    RECOMPUTE = "recompute"
    COLLISION_RECOMPUTE = "collision_recompute"


@dataclass(frozen=True)
class TokenTransportDecision:
    """One cache-entry decision after geometry correspondence."""

    source_token_index: int
    target_token_index: int | None
    action: TransportAction
    reason: str
    target_pixel_xy: tuple[float, float] | None = None
    world_point_m: tuple[float, float, float] | None = None

    @property
    def reusable(self) -> bool:
        return self.action in {
            TransportAction.SAME_TOKEN_REUSE,
            TransportAction.TRANSPORT,
        }


@dataclass(frozen=True)
class GeoReuseTransportPlan:
    """Geometry-aware cache plan for one visual token stream."""

    source_token_count: int
    candidate_count: int
    decisions: tuple[TokenTransportDecision, ...]
    same_token_reuse_count: int
    transported_token_count: int
    collision_recompute_count: int
    recompute_count: int
    reusable_count: int

    @property
    def reuse_rate(self) -> float:
        return self.reusable_count / self.candidate_count if self.candidate_count else 0.0

    @property
    def transport_rate(self) -> float:
        return (
            self.transported_token_count / self.candidate_count if self.candidate_count else 0.0
        )

    @property
    def recompute_rate(self) -> float:
        return self.recompute_count / self.candidate_count if self.candidate_count else 0.0


def build_georeuse_transport_plan(
    correspondence: TokenCorrespondence,
    *,
    candidate_source_tokens: Iterable[int] | None = None,
    allow_transport: bool = True,
    drop_target_collisions: bool = True,
) -> GeoReuseTransportPlan:
    """Build a geometry-aware reuse/transport/recompute plan.

    `candidate_source_tokens` lets callers start from another selector, such as
    VLA-Cache's visual-static patches. Valid same-token correspondences remain
    same-position cache reuse. Valid moved correspondences become transport
    candidates when enabled. Invalid, occluded, or collision-prone candidates are
    marked for recomputation.
    """

    source_tokens = np.asarray(correspondence.source_token_indices, dtype=np.int64)
    target_tokens = np.asarray(correspondence.target_token_indices, dtype=np.int64)
    valid_mask = np.asarray(correspondence.valid_mask, dtype=np.bool_)
    source_count = int(source_tokens.shape[0])
    _validate_correspondence_shapes(correspondence, source_count)

    candidates = _candidate_tuple(candidate_source_tokens, source_count)
    decisions = [
        _decision_for_token(
            token=token,
            target_token=int(target_tokens[token]),
            source_token=int(source_tokens[token]),
            valid=bool(valid_mask[token]),
            target_pixel=correspondence.target_pixels[token],
            world_point=correspondence.world_points_m[token],
            allow_transport=allow_transport,
        )
        for token in candidates
    ]
    if drop_target_collisions:
        decisions = _drop_collisions(decisions)
    counts = _count_decisions(decisions)

    return GeoReuseTransportPlan(
        source_token_count=source_count,
        candidate_count=len(candidates),
        decisions=tuple(decisions),
        same_token_reuse_count=counts[TransportAction.SAME_TOKEN_REUSE],
        transported_token_count=counts[TransportAction.TRANSPORT],
        collision_recompute_count=counts[TransportAction.COLLISION_RECOMPUTE],
        recompute_count=(
            counts[TransportAction.RECOMPUTE]
            + counts[TransportAction.COLLISION_RECOMPUTE]
        ),
        reusable_count=(
            counts[TransportAction.SAME_TOKEN_REUSE]
            + counts[TransportAction.TRANSPORT]
        ),
    )


def static_patch_georeuse_plan(
    *,
    selected_static_patches: Iterable[int],
    correspondence: TokenCorrespondence,
    allow_transport: bool = True,
    drop_target_collisions: bool = True,
) -> GeoReuseTransportPlan:
    """Build a GeoReuse plan starting from official VLA-Cache static patches."""

    return build_georeuse_transport_plan(
        correspondence,
        candidate_source_tokens=selected_static_patches,
        allow_transport=allow_transport,
        drop_target_collisions=drop_target_collisions,
    )


def _decision_for_token(
    *,
    token: int,
    target_token: int,
    source_token: int,
    valid: bool,
    target_pixel: np.ndarray,
    world_point: np.ndarray,
    allow_transport: bool,
) -> TokenTransportDecision:
    if not valid or target_token < 0:
        return TokenTransportDecision(
            source_token_index=token,
            target_token_index=None,
            action=TransportAction.RECOMPUTE,
            reason="no valid geometry correspondence",
        )
    if target_token == source_token:
        return TokenTransportDecision(
            source_token_index=token,
            target_token_index=target_token,
            action=TransportAction.SAME_TOKEN_REUSE,
            reason="geometry confirms same image token",
            target_pixel_xy=_finite_pair(target_pixel),
            world_point_m=_finite_triple(world_point),
        )
    if not allow_transport:
        return TokenTransportDecision(
            source_token_index=token,
            target_token_index=target_token,
            action=TransportAction.RECOMPUTE,
            reason="valid moved token but transport disabled",
            target_pixel_xy=_finite_pair(target_pixel),
            world_point_m=_finite_triple(world_point),
        )
    return TokenTransportDecision(
        source_token_index=token,
        target_token_index=target_token,
        action=TransportAction.TRANSPORT,
        reason="geometry transports cache entry to moved image token",
        target_pixel_xy=_finite_pair(target_pixel),
        world_point_m=_finite_triple(world_point),
    )


def _drop_collisions(
    decisions: list[TokenTransportDecision],
) -> list[TokenTransportDecision]:
    reusable_targets = [
        decision.target_token_index
        for decision in decisions
        if decision.reusable and decision.target_token_index is not None
    ]
    collisions = {
        target for target, count in Counter(reusable_targets).items() if count > 1
    }
    if not collisions:
        return decisions
    return [
        TokenTransportDecision(
            source_token_index=decision.source_token_index,
            target_token_index=decision.target_token_index,
            action=TransportAction.COLLISION_RECOMPUTE,
            reason="multiple source tokens map to target token",
            target_pixel_xy=decision.target_pixel_xy,
            world_point_m=decision.world_point_m,
        )
        if decision.target_token_index in collisions and decision.reusable
        else decision
        for decision in decisions
    ]


def _candidate_tuple(
    candidate_source_tokens: Iterable[int] | None,
    source_count: int,
) -> tuple[int, ...]:
    if candidate_source_tokens is None:
        return tuple(range(source_count))
    candidates = tuple(dict.fromkeys(int(token) for token in candidate_source_tokens))
    if any(token < 0 or token >= source_count for token in candidates):
        raise ValueError("candidate_source_tokens contains an out-of-range token")
    return candidates


def _validate_correspondence_shapes(
    correspondence: TokenCorrespondence,
    source_count: int,
) -> None:
    if correspondence.target_token_indices.shape != (source_count,):
        raise ValueError("target_token_indices shape must match source tokens")
    if correspondence.valid_mask.shape != (source_count,):
        raise ValueError("valid_mask shape must match source tokens")
    if correspondence.target_pixels.shape != (source_count, 2):
        raise ValueError("target_pixels shape must be (N, 2)")
    if correspondence.world_points_m.shape != (source_count, 3):
        raise ValueError("world_points_m shape must be (N, 3)")


def _finite_pair(values: np.ndarray) -> tuple[float, float] | None:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (2,):
        return None
    pair = (float(values[0]), float(values[1]))
    return pair if isfinite(pair[0]) and isfinite(pair[1]) else None


def _finite_triple(values: np.ndarray) -> tuple[float, float, float] | None:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (3,):
        return None
    triple = (float(values[0]), float(values[1]), float(values[2]))
    return triple if all(isfinite(value) for value in triple) else None


def _count_decisions(
    decisions: list[TokenTransportDecision],
) -> dict[TransportAction, int]:
    counts = {
        TransportAction.SAME_TOKEN_REUSE: 0,
        TransportAction.TRANSPORT: 0,
        TransportAction.RECOMPUTE: 0,
        TransportAction.COLLISION_RECOMPUTE: 0,
    }
    for decision in decisions:
        counts[decision.action] += 1
    return counts
