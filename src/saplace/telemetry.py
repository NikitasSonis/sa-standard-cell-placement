"""Per-temperature-step statistics and exploration -> exploitation transition metrics (RQ4)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

# Below this uphill acceptance rate the system is treated as frozen for specific-heat analysis;
# otherwise Var/T^2 explodes from sampling noise as T -> 0.
MIN_ACTIVE_UPHILL_RATE = 0.01

HISTORY_FIELDS = (
    "step",
    "iteration",
    "T",
    "cost",
    "best_cost",
    "moves",
    "accepted",
    "accept_rate",
    "uphill_proposed",
    "uphill_accepted",
    "uphill_accept_rate",
    "mean_uphill_delta",
    "cost_mean",
    "cost_var",
    "specific_heat",
)


@dataclass(slots=True)
class StepRecord:
    step: int
    iteration: int
    T: float
    cost: int
    best_cost: int
    moves: int
    accepted: int
    accept_rate: float
    uphill_proposed: int
    uphill_accepted: int
    uphill_accept_rate: float
    mean_uphill_delta: float
    cost_mean: float
    cost_var: float
    specific_heat: float

    def as_dict(self) -> dict:
        return asdict(self)


def make_step_record(
    *,
    step: int,
    iteration: int,
    T: float,
    cost: int,
    best_cost: int,
    moves: int,
    accepted: int,
    uphill_proposed: int,
    uphill_accepted: int,
    uphill_delta_sum: int,
    cost_sum: int,
    cost_sq_sum: int,
) -> StepRecord:
    nan = math.nan
    mean = cost_sum / moves if moves else nan
    var = max(cost_sq_sum / moves - mean * mean, 0.0) if moves else nan
    return StepRecord(
        step=step,
        iteration=iteration,
        T=T,
        cost=cost,
        best_cost=best_cost,
        moves=moves,
        accepted=accepted,
        accept_rate=accepted / moves if moves else nan,
        uphill_proposed=uphill_proposed,
        uphill_accepted=uphill_accepted,
        uphill_accept_rate=uphill_accepted / uphill_proposed if uphill_proposed else nan,
        mean_uphill_delta=uphill_delta_sum / uphill_proposed if uphill_proposed else nan,
        cost_mean=mean,
        cost_var=var,
        specific_heat=var / (T * T) if T > 0 else nan,
    )


def transition_by_acceptance(
    temperatures: Sequence[float],
    uphill_rates: Sequence[float],
    threshold: float = 0.1,
) -> float | None:
    """First temperature (in annealing order) at which uphill acceptance drops below threshold."""
    for T, rate in zip(temperatures, uphill_rates, strict=True):
        if T > 0 and not math.isnan(rate) and rate < threshold:
            return T
    return None


def transition_by_specific_heat(
    temperatures: Sequence[float],
    specific_heats: Sequence[float],
    uphill_rates: Sequence[float],
    min_uphill_rate: float = MIN_ACTIVE_UPHILL_RATE,
) -> float | None:
    """Temperature of the specific-heat peak C(T) = Var(cost)/T^2 (Kirkpatrick et al., 1983)."""
    best_T, best_c = None, -math.inf
    for T, c, rate in zip(temperatures, specific_heats, uphill_rates, strict=True):
        if T <= 0 or math.isnan(c) or math.isnan(rate) or rate < min_uphill_rate:
            continue
        if c > best_c:
            best_T, best_c = T, c
    return best_T
