"""Simulator adapter contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from georeuse.types import ObservationFrame


@dataclass(frozen=True)
class SimulatorTaskSpec:
    """Stable descriptor for one benchmark task."""

    benchmark: str
    suite: str
    task_id: int
    task_name: str
    language_instruction: str
    metadata: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.benchmark:
            raise ValueError("benchmark must be non-empty")
        if not self.suite:
            raise ValueError("suite must be non-empty")
        if self.task_id < 0:
            raise ValueError("task_id must be non-negative")
        if not self.task_name:
            raise ValueError("task_name must be non-empty")
        if not self.language_instruction:
            raise ValueError("language_instruction must be non-empty")


@dataclass(frozen=True)
class SimulatorStep:
    """One simulator observation step after adapter normalization."""

    task: SimulatorTaskSpec
    step_index: int
    observation: ObservationFrame
    done: bool
    reward: float | None = None
    info: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.step_index < 0:
            raise ValueError("step_index must be non-negative")


class SimulatorAdapter(Protocol):
    """Minimal interface required by GeoReuse simulator lanes."""

    def reset(self, task: SimulatorTaskSpec) -> SimulatorStep:
        """Reset the simulator to a task and return the initial normalized observation."""

    def step(self, action: object) -> SimulatorStep:
        """Apply an action and return the next normalized observation."""
