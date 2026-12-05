"""KV-cache token transport utilities."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CacheTokenMove:
    """Copy one cached token state from a previous source position to a target position."""

    source_token_id: int
    target_token_id: int


@dataclass(frozen=True)
class CacheTransportSummary:
    """Summary of an in-place cache transport operation."""

    requested_move_count: int
    applied_move_count: int
    layer_count: int
    sequence_length: int
    start_layer_idx: int = 0


def apply_dynamic_cache_token_transport(
    past_key_values: Any,
    moves: Iterable[CacheTokenMove],
    *,
    start_layer_idx: int = 0,
) -> CacheTransportSummary:
    """Copy source-token KV states into target-token slots for every cache layer.

    The upstream VLA-Cache implementation reuses a previous-frame `DynamicCache`
    and skips current visual-token positions. Transport therefore means updating
    the previous cache before the forward pass so a skipped current target slot
    contains the prior source region's KV state.
    """

    move_tuple = tuple(
        move
        for move in moves
        if int(move.source_token_id) != int(move.target_token_id)
    )
    if start_layer_idx < 0:
        raise ValueError("start_layer_idx must be non-negative")
    if past_key_values is None:
        return CacheTransportSummary(
            requested_move_count=len(move_tuple),
            applied_move_count=0,
            layer_count=0,
            sequence_length=0,
            start_layer_idx=start_layer_idx,
        )
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if not key_cache or not value_cache:
        return CacheTransportSummary(
            requested_move_count=len(move_tuple),
            applied_move_count=0,
            layer_count=0,
            sequence_length=0,
            start_layer_idx=start_layer_idx,
        )
    sequence_length = int(key_cache[0].shape[-2])
    _validate_moves(move_tuple, sequence_length)
    if start_layer_idx > len(key_cache):
        raise ValueError("start_layer_idx exceeds cache layer count")
    if not move_tuple:
        return CacheTransportSummary(
            requested_move_count=0,
            applied_move_count=0,
            layer_count=max(0, len(key_cache) - start_layer_idx),
            sequence_length=sequence_length,
            start_layer_idx=start_layer_idx,
        )

    import torch

    reference_tensor = key_cache[0]
    source_index = torch.tensor(
        [move.source_token_id for move in move_tuple],
        dtype=torch.long,
        device=reference_tensor.device,
    )
    target_index = torch.tensor(
        [move.target_token_id for move in move_tuple],
        dtype=torch.long,
        device=reference_tensor.device,
    )

    applied_layers = 0
    for layer_idx, (key_states, value_states) in enumerate(
        zip(key_cache[start_layer_idx:], value_cache[start_layer_idx:], strict=True),
        start=start_layer_idx,
    ):
        if len(key_states) == 0 or len(value_states) == 0:
            continue
        if key_states.shape[-2] != sequence_length or value_states.shape[-2] != sequence_length:
            raise ValueError(f"cache layer {layer_idx} sequence length mismatch")
        # index_select owns its storage, preserving a snapshot even for cyclic moves.
        source_keys = key_states.index_select(2, source_index)
        source_values = value_states.index_select(2, source_index)
        key_states.index_copy_(2, target_index, source_keys)
        value_states.index_copy_(2, target_index, source_values)
        applied_layers += 1

    return CacheTransportSummary(
        requested_move_count=len(move_tuple),
        applied_move_count=len(move_tuple) if applied_layers else 0,
        layer_count=applied_layers,
        sequence_length=sequence_length,
        start_layer_idx=start_layer_idx,
    )


def _validate_moves(moves: tuple[CacheTokenMove, ...], sequence_length: int) -> None:
    targets = [int(move.target_token_id) for move in moves]
    if len(targets) != len(set(targets)):
        raise ValueError("cache transport moves contain duplicate target tokens")
    for move in moves:
        if move.source_token_id < 0 or move.source_token_id >= sequence_length:
            raise ValueError("cache transport source token out of range")
        if move.target_token_id < 0 or move.target_token_id >= sequence_length:
            raise ValueError("cache transport target token out of range")
