"""Cooling schedules (strategy pattern).

Schedules are created from config before T0 is known (T0 may be auto-calibrated), then
`bind(T0, T_min, moves_per_temp)` resolves parameters that depend on it, e.g. a linear
step matched to the length of a reference exponential schedule.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass


def exponential_level_count(T0: float, T_min: float, alpha: float) -> int:
    """Number of temperature levels T0 * alpha^k that are >= T_min."""
    if T0 < T_min:
        return 1
    return math.floor(math.log(T_min / T0) / math.log(alpha) + 1e-9) + 1


class CoolingSchedule(ABC):
    is_quench = False
    move_budget: int | None = None

    @abstractmethod
    def next_temperature(self, T: float) -> float: ...

    @abstractmethod
    def describe(self) -> str: ...

    @property
    def kind(self) -> str:
        return type(self).__name__.removesuffix("Schedule").lower()

    def bind(self, T0: float, T_min: float, moves_per_temp: int) -> CoolingSchedule:
        return self


@dataclass(frozen=True)
class ExponentialSchedule(CoolingSchedule):
    alpha: float

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")

    def next_temperature(self, T: float) -> float:
        return T * self.alpha

    def describe(self) -> str:
        return f"exponential(alpha={self.alpha:g})"


@dataclass(frozen=True)
class LinearSchedule(CoolingSchedule):
    """T_{k+1} = T_k - c. If `match_alpha` is set, c is chosen so the schedule has the same
    number of temperature levels between T0 and T_min as exponential(match_alpha)."""

    c: float | None = None
    match_alpha: float | None = None

    def __post_init__(self) -> None:
        if (self.c is None) == (self.match_alpha is None):
            raise ValueError("linear schedule needs exactly one of 'c' or 'match_alpha'")
        if self.c is not None and self.c <= 0.0:
            raise ValueError("c must be > 0")
        if self.match_alpha is not None and not 0.0 < self.match_alpha < 1.0:
            raise ValueError("match_alpha must be in (0, 1)")

    def bind(self, T0: float, T_min: float, moves_per_temp: int) -> LinearSchedule:
        if self.c is not None:
            return self
        levels = exponential_level_count(T0, T_min, self.match_alpha)
        c = (T0 - T_min) / (levels - 1) if levels > 1 else max(T0 - T_min, T0)
        return LinearSchedule(c=c)

    def next_temperature(self, T: float) -> float:
        return T - self.c

    def describe(self) -> str:
        if self.c is None:
            return f"linear(match_alpha={self.match_alpha:g})"
        return f"linear(c={self.c:.6g})"


@dataclass(frozen=True)
class QuenchSchedule(CoolingSchedule):
    """Greedy baseline: T = 0, only non-worsening moves are accepted.

    Runs for a fixed move budget: either `max_moves`, or the total move count of an
    exponential(match_alpha) schedule so that the comparison is at equal effort.
    """

    max_moves: int | None = None
    match_alpha: float | None = None

    is_quench = True

    def __post_init__(self) -> None:
        if self.max_moves is not None and self.match_alpha is not None:
            raise ValueError("quench schedule takes 'max_moves' or 'match_alpha', not both")
        if self.max_moves is not None and self.max_moves < 1:
            raise ValueError("max_moves must be >= 1")
        if self.match_alpha is not None and not 0.0 < self.match_alpha < 1.0:
            raise ValueError("match_alpha must be in (0, 1)")

    @property
    def move_budget(self) -> int | None:  # type: ignore[override]
        return self.max_moves

    def bind(self, T0: float, T_min: float, moves_per_temp: int) -> QuenchSchedule:
        if self.match_alpha is None:
            return self
        levels = exponential_level_count(T0, T_min, self.match_alpha)
        return QuenchSchedule(max_moves=levels * moves_per_temp)

    def next_temperature(self, T: float) -> float:
        return 0.0

    def describe(self) -> str:
        if self.match_alpha is not None:
            return f"quench(match_alpha={self.match_alpha:g})"
        return f"quench(max_moves={self.max_moves})"


def make_schedule(
    kind: str,
    *,
    alpha: float | None = None,
    c: float | None = None,
    match_alpha: float | None = None,
    max_moves: int | None = None,
) -> CoolingSchedule:
    if kind == "exponential":
        if alpha is None:
            raise ValueError("exponential schedule needs 'alpha'")
        return ExponentialSchedule(alpha)
    if kind == "linear":
        return LinearSchedule(c=c, match_alpha=match_alpha)
    if kind == "quench":
        return QuenchSchedule(max_moves=max_moves, match_alpha=match_alpha)
    raise ValueError(f"unknown schedule kind {kind!r}")
