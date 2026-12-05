"""Observation-only cache metadata; not a reuse policy or neural-safety oracle."""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace


def _index(value: int) -> int:
    if isinstance(value, bool):
        raise ValueError("Boolean indices are ambiguous")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError("Expected integer index") from error
    if result < 0:
        raise ValueError("Indices must be non-negative")
    return result


@dataclass(frozen=True)
class FrameReference:
    """Address of saved RGB/depth/pose evidence, not evidence of state coherence."""

    episode: int
    query: int
    camera: str
    reference: str

    def __post_init__(self) -> None:
        _index(self.episode)
        _index(self.query)
        if self.camera not in ("primary", "wrist") or not isinstance(self.reference, str) \
                or not self.reference:
            raise ValueError("Frame requires camera and nonempty evidence reference")


@dataclass(frozen=True)
class LayerLayout:
    """KV tensor contract with sequence axis removed; observed per layer."""

    length: int
    key_shape: tuple[int, ...]
    value_shape: tuple[int, ...]
    key_dtype: str
    value_dtype: str

    def __post_init__(self) -> None:
        _index(self.length)
        for shape in (self.key_shape, self.value_shape):
            if not isinstance(shape, tuple) or len(shape) != 3:
                raise ValueError("Expected immutable batch/head/dimension shape")
            for dimension in shape:
                if _index(dimension) == 0:
                    raise ValueError("Tensor dimensions must be positive")
        if self.key_shape != self.value_shape or any(
            not isinstance(dtype, str) or not dtype for dtype in (self.key_dtype, self.value_dtype)
        ):
            raise ValueError("Unsupported KV tensor contract")


@dataclass(frozen=True)
class CopyRecord:
    query: int
    source: int
    target: int


@dataclass(frozen=True)
class SlotProvenance:
    computation_query: int | None = None
    computation_position: int | None = None
    frame: FrameReference | None = None
    copies: tuple[CopyRecord, ...] = ()
    unknown_reason: str | None = "unobserved"

    @property
    def known(self) -> bool:
        return self.computation_query is not None and self.unknown_reason is None


class CacheSlotLedger:
    """Transactional metadata for one explicitly associated cache lineage.

    Hook code must separately prove alias/decoder-write identity. This class owns
    no tensors and does not infer a write from an update call or a new object.
    Even a known computation epoch does not establish fresh conditioning.
    """

    def __init__(self) -> None:
        self.episode = -1
        self.last_query = -1
        self.layouts: tuple[LayerLayout, ...] = ()
        self.layers: tuple[tuple[SlotProvenance, ...], ...] = ()
        self._query: int | None = None
        self._layouts: list[LayerLayout] = []
        self._layers: list[list[SlotProvenance]] = []

    def reset(self, episode: int, layouts: Iterable[LayerLayout] = ()) -> None:
        if self._query is not None:
            raise ValueError("Cannot reset an active query")
        self.episode = _index(episode)
        self.last_query = -1
        self.layouts = tuple(layouts)
        self.layers = tuple(tuple(SlotProvenance() for _ in range(item.length))
                            for item in self.layouts)

    def begin_query(self, query: int) -> None:
        query = _index(query)
        if self.episode < 0 or self._query is not None or query <= self.last_query:
            raise ValueError("Reset first; queries must be nonnested and strictly increasing")
        self._query = query
        self._layouts = list(self.layouts)
        self._layers = [list(layer) for layer in self.layers]

    def _active(self) -> int:
        if self._query is None:
            raise ValueError("No active query")
        return self._query

    def observe_reconstruction(
        self, layouts: Iterable[LayerLayout], *, verified_alias: bool,
    ) -> None:
        self._active()
        incoming = tuple(layouts)
        if verified_alias and incoming == tuple(self._layouts):
            return
        self._layouts = list(incoming)
        self._layers = [[SlotProvenance(unknown_reason="unverified reconstruction")
                         for _ in range(item.length)] for item in incoming]

    def observe_decoder_write(
        self, layer: int, positions: Iterable[int], layout: LayerLayout, *,
        frames: Mapping[int, FrameReference] | None = None,
    ) -> None:
        """Positions are actual destinations, including append offsets, not hints."""
        query = self._active()
        layer = _index(layer)
        positions = tuple(_index(position) for position in positions)
        if layer > len(self._layers) or len(set(positions)) != len(positions):
            raise ValueError("Skipped layer or duplicate decoder positions")
        if any(position >= layout.length for position in positions):
            raise ValueError("Decoder destination out of range")
        frames = dict(frames or {})
        if any(position not in positions for position in frames):
            raise ValueError("Frame supplied for an unwritten destination")
        if any(frame.episode != self.episode or frame.query != query for frame in frames.values()):
            raise ValueError("Fresh decoder write needs current episode/query frame")
        if layer == len(self._layers):
            previous: list[SlotProvenance] = []
        else:
            old = self._layouts[layer]
            if layout.length < old.length:
                raise ValueError("Decoder write cannot imply crop; observe crop separately")
            previous = list(self._layers[layer])
            if replace(old, length=layout.length) != layout:
                previous = [SlotProvenance(unknown_reason="tensor contract changed")
                            for _ in range(old.length)]
        previous = previous[:layout.length]
        previous.extend(SlotProvenance() for _ in range(layout.length - len(previous)))
        for position in positions:
            previous[position] = SlotProvenance(query, position, frames.get(position), (), None)
        if layer == len(self._layers):
            self._layers.append(previous)
            self._layouts.append(layout)
        else:
            self._layers[layer] = previous
            self._layouts[layer] = layout

    def observe_transport(
        self, moves: Iterable[tuple[int, int]], *, start_layer: int = 0,
        applied_layers: Iterable[int] | None = None,
    ) -> None:
        """Call only for a proven completed copy; source metadata is snapshotted."""
        query = self._active()
        start_layer = _index(start_layer)
        if start_layer > len(self._layers):
            raise ValueError("Transport start exceeds layer count")
        checked_moves = tuple((_index(source), _index(target)) for source, target in moves)
        moves = tuple((source, target) for source, target in checked_moves if source != target)
        if len({target for _, target in moves}) != len(moves):
            raise ValueError("Duplicate transport targets")
        layers = (tuple(range(start_layer, len(self._layers))) if applied_layers is None
                  else tuple(_index(layer) for layer in applied_layers))
        if len(set(layers)) != len(layers) or any(
            layer < start_layer or layer >= len(self._layers) for layer in layers
        ):
            raise ValueError("Invalid applied transport layers")
        for layer in layers:
            if any(max(source, target) >= len(self._layers[layer]) for source, target in moves):
                raise ValueError("Transport destination/source out of range")
        for layer in layers:
            sources = tuple(self._layers[layer][source] for source, _ in moves)
            for (source, target), state in zip(moves, sources, strict=True):
                self._layers[layer][target] = replace(
                    state, copies=state.copies + (CopyRecord(query, source, target),),
                )

    def observe_crop(self, lengths: Iterable[int]) -> None:
        self._active()
        lengths = tuple(_index(length) for length in lengths)
        if len(lengths) != len(self._layers) or any(
            length > len(layer) for length, layer in zip(lengths, self._layers, strict=True)
        ):
            raise ValueError("Crop must match observed layers and cannot extend")
        for layer, length in enumerate(lengths):
            self._layers[layer] = self._layers[layer][:length]
            self._layouts[layer] = replace(self._layouts[layer], length=length)

    def invalidate(self, reason: str) -> None:
        self._active()
        if not reason:
            raise ValueError("Unknown provenance requires reason")
        self._layers = [[SlotProvenance(unknown_reason=reason) for _ in layer]
                        for layer in self._layers]

    def finish_query(self, *, succeeded: bool) -> None:
        query = self._active()
        if not succeeded:
            # Cache tensors may already be mutated: metadata rollback would lie.
            self.invalidate("failed query; cache rollback unproven")
        self.layouts = tuple(self._layouts)
        self.layers = tuple(tuple(layer) for layer in self._layers)
        self.last_query = query
        self._query = None
        self._layouts = []
        self._layers = []

    def snapshot(self) -> tuple[tuple[SlotProvenance, ...], ...]:
        """Committed records only; immutable and independent of pending writes."""
        return self.layers

    def pending_snapshot(self) -> tuple[tuple[SlotProvenance, ...], ...]:
        """Read-only provisional writes, not a successful-query commit."""
        self._active()
        return tuple(tuple(layer) for layer in self._layers)
