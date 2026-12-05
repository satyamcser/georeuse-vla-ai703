"""In-memory neural-state cache primitives."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import replace

from georeuse.types import CacheAddress, CacheEntry, CoherenceStatus


class NeuralStateCache:
    """Deterministic in-memory cache for neural states keyed by geometry addresses."""

    def __init__(self, *, capacity: int | None = None) -> None:
        if capacity is not None and capacity <= 0:
            raise ValueError("capacity must be positive when provided")
        self._capacity = capacity
        self._entries: OrderedDict[CacheAddress, CacheEntry] = OrderedDict()

    @property
    def capacity(self) -> int | None:
        return self._capacity

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, address: CacheAddress) -> bool:
        return address in self._entries

    def __iter__(self) -> Iterator[CacheEntry]:
        return iter(self._entries.values())

    def clear(self) -> None:
        self._entries.clear()

    def insert(self, entry: CacheEntry) -> None:
        """Insert or replace an entry and evict least-recently-used entries if needed."""

        if entry.address in self._entries:
            del self._entries[entry.address]
        self._entries[entry.address] = entry
        self._evict_over_capacity()

    def get(self, address: CacheAddress, *, touch: bool = True) -> CacheEntry | None:
        """Return an entry, optionally updating its LRU position."""

        entry = self._entries.get(address)
        if entry is None:
            return None
        if touch:
            self._entries.move_to_end(address)
        return entry

    def require(self, address: CacheAddress, *, touch: bool = True) -> CacheEntry:
        entry = self.get(address, touch=touch)
        if entry is None:
            raise KeyError(address)
        return entry

    def remove(self, address: CacheAddress) -> CacheEntry | None:
        return self._entries.pop(address, None)

    def invalidate(
        self,
        address: CacheAddress,
        status: CoherenceStatus = CoherenceStatus.STALE,
    ) -> CacheEntry | None:
        """Mark an entry physically invalid while preserving it for auditability."""

        if status is CoherenceStatus.VALID:
            raise ValueError("invalidate status must not be VALID")
        entry = self._entries.get(address)
        if entry is None:
            return None
        invalidated = replace(entry, coherence=status)
        self._entries[address] = invalidated
        return invalidated

    def invalidate_many(
        self,
        addresses: Iterable[CacheAddress],
        status: CoherenceStatus = CoherenceStatus.STALE,
    ) -> int:
        count = 0
        for address in addresses:
            if self.invalidate(address, status=status) is not None:
                count += 1
        return count

    def lookup_valid(self, address: CacheAddress, *, touch: bool = True) -> CacheEntry | None:
        entry = self.get(address, touch=touch)
        if entry is None or entry.coherence is not CoherenceStatus.VALID:
            return None
        return entry

    def entries_for_layer(self, layer: int) -> list[CacheEntry]:
        if layer < 0:
            raise ValueError("layer must be non-negative")
        return [entry for entry in self._entries.values() if entry.address.layer == layer]

    def _evict_over_capacity(self) -> None:
        if self._capacity is None:
            return
        while len(self._entries) > self._capacity:
            self._entries.popitem(last=False)
