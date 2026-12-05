"""Baseline reuse policies for early GeoReuse experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from georeuse.cache import NeuralStateCache
from georeuse.coherence import DepthCoherenceConfig, validate_entry_coherence
from georeuse.types import CacheAddress, CoherenceStatus, ObservationFrame, ReuseDecision


class ReusePolicy(Protocol):
    """Policy interface that emits a reuse/recompute decision."""

    def decide(self, cache: NeuralStateCache, address: CacheAddress) -> ReuseDecision:
        """Decide whether the requested address can reuse cached neural state."""


@dataclass(frozen=True)
class NoReusePolicy:
    """Always recompute. This is the no-cache baseline."""

    reason: str = "no-cache baseline"

    def decide(self, cache: NeuralStateCache, address: CacheAddress) -> ReuseDecision:
        return ReuseDecision(reuse=False, address=address, reason=self.reason, score=0.0)


@dataclass(frozen=True)
class ExactAddressReusePolicy:
    """Reuse only when the exact cache address exists and is coherent."""

    hit_reason: str = "exact address hit"
    miss_reason: str = "exact address miss"

    def decide(self, cache: NeuralStateCache, address: CacheAddress) -> ReuseDecision:
        entry = cache.get(address)
        if entry is None:
            return ReuseDecision(reuse=False, address=address, reason=self.miss_reason, score=0.0)
        if entry.coherence is not CoherenceStatus.VALID:
            return ReuseDecision(
                reuse=False,
                address=address,
                reason=f"exact address {entry.coherence.value}",
                score=0.0,
            )
        return ReuseDecision(reuse=True, address=address, reason=self.hit_reason, score=1.0)


@dataclass(frozen=True)
class ImageTokenReusePolicy:
    """Image-coordinate baseline: match layer and token id, ignoring physical voxel."""

    hit_reason: str = "image-token hit"

    def decide(self, cache: NeuralStateCache, address: CacheAddress) -> ReuseDecision:
        if address.token_index is None:
            return ReuseDecision(
                reuse=False,
                address=address,
                reason="image-token address missing token_index",
                score=0.0,
            )
        for entry in cache.entries_for_layer(address.layer):
            if entry.address.token_index != address.token_index:
                continue
            if entry.coherence is not CoherenceStatus.VALID:
                return ReuseDecision(
                    reuse=False,
                    address=entry.address,
                    reason=f"image-token {entry.coherence.value}",
                    score=0.0,
                )
            return ReuseDecision(
                reuse=True,
                address=entry.address,
                reason=self.hit_reason,
                score=1.0,
            )
        return ReuseDecision(reuse=False, address=address, reason="image-token miss", score=0.0)


@dataclass(frozen=True)
class GeometryAddressReusePolicy:
    """Geometry baseline: match layer and physical voxel, ignoring token movement."""

    hit_reason: str = "geometry-address hit"

    def decide(self, cache: NeuralStateCache, address: CacheAddress) -> ReuseDecision:
        for entry in cache.entries_for_layer(address.layer):
            if entry.address.voxel != address.voxel:
                continue
            if entry.coherence is not CoherenceStatus.VALID:
                return ReuseDecision(
                    reuse=False,
                    address=entry.address,
                    reason=f"geometry-address {entry.coherence.value}",
                    score=0.0,
                )
            return ReuseDecision(
                reuse=True,
                address=entry.address,
                reason=self.hit_reason,
                score=1.0,
            )
        return ReuseDecision(
            reuse=False,
            address=address,
            reason="geometry-address miss",
            score=0.0,
        )


@dataclass(frozen=True)
class CoherenceAwareGeometryReusePolicy:
    """Geometry-addressed reuse with physical cache-coherence validation."""

    observation: ObservationFrame
    current_step: int
    coherence_config: DepthCoherenceConfig = DepthCoherenceConfig()
    hit_reason: str = "geometry-address coherent hit"

    def decide(self, cache: NeuralStateCache, address: CacheAddress) -> ReuseDecision:
        for entry in cache.entries_for_layer(address.layer):
            if entry.address.voxel != address.voxel:
                continue
            if entry.coherence is not CoherenceStatus.VALID:
                return ReuseDecision(
                    reuse=False,
                    address=entry.address,
                    reason=f"geometry-address {entry.coherence.value}",
                    score=0.0,
                )
            coherence = validate_entry_coherence(
                entry,
                self.observation,
                current_step=self.current_step,
                config=self.coherence_config,
            )
            if not coherence.coherent:
                return ReuseDecision(
                    reuse=False,
                    address=entry.address,
                    reason=f"coherence {coherence.status.value}: {coherence.reason}",
                    score=0.0,
                )
            return ReuseDecision(
                reuse=True,
                address=entry.address,
                reason=self.hit_reason,
                score=1.0,
            )
        return ReuseDecision(
            reuse=False,
            address=address,
            reason="geometry-address miss",
            score=0.0,
        )
