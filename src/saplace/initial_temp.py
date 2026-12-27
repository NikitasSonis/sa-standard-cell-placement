"""Initial temperature calibration (White, 1984)."""

from __future__ import annotations

import math
import random

from .hpwl import IncrementalHPWL
from .moves import propose_move
from .placement import Placement


def estimate_initial_temperature(
    evaluator: IncrementalHPWL,
    placement: Placement,
    rng: random.Random,
    samples: int = 500,
    target_acceptance: float = 0.9,
) -> float:
    """T0 such that an average uphill move is accepted with probability `target_acceptance`.

    T0 = -mean(delta+) / ln(chi0), estimated from random moves on the current placement.
    """
    if not 0.0 < target_acceptance < 1.0:
        raise ValueError("target_acceptance must be in (0, 1)")
    num_cells = placement.num_cells
    num_slots = placement.grid.num_slots
    uphill = []
    for _ in range(samples):
        a, t = propose_move(rng.random, num_cells, num_slots, placement.slot_of_cell)
        d = evaluator.delta(a, t)
        if d > 0:
            uphill.append(d)
    if not uphill:
        return 1.0
    return -(sum(uphill) / len(uphill)) / math.log(target_acceptance)
