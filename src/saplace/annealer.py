"""Simulated annealing placement engine."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from .hpwl import IncrementalHPWL, total_hpwl
from .initial_temp import estimate_initial_temperature
from .netlist import Netlist
from .placement import Grid, Placement
from .schedules import CoolingSchedule
from .telemetry import StepRecord, make_step_record

# Relative tolerance so a linear schedule landing exactly on T_min is not cut short by rounding.
_T_MIN_TOLERANCE = 1e-9


@dataclass(frozen=True)
class AnnealParams:
    T0: float | None = 1000.0  # None -> auto-calibrate to target_acceptance
    T_min: float = 0.01
    moves_per_cell: int = 10
    max_moves: int | None = None
    frozen_uphill_rate: float = 0.005
    frozen_patience: int | None = None  # None disables frozen detection
    target_acceptance: float = 0.9
    t0_samples: int = 500
    validate: bool = False
    record_history: bool = True
    record_trajectory: bool = False  # placement after every temperature step (for animations)

    def __post_init__(self) -> None:
        if self.T0 is not None and self.T0 <= 0:
            raise ValueError("T0 must be > 0 (use None for auto)")
        if self.T_min <= 0:
            raise ValueError("T_min must be > 0")
        if self.moves_per_cell < 1:
            raise ValueError("moves_per_cell must be >= 1")
        if self.max_moves is not None and self.max_moves < 1:
            raise ValueError("max_moves must be >= 1")
        if self.frozen_patience is not None and self.frozen_patience < 1:
            raise ValueError("frozen_patience must be >= 1")


@dataclass
class AnnealResult:
    schedule: str
    T0: float
    final_T: float
    initial_hpwl: int
    final_hpwl: int
    best_hpwl: int
    total_iterations: int
    accepted_moves: int
    temperature_steps: int
    moves_per_temp: int
    stop_reason: str
    execution_time_sec: float
    cpu_time_sec: float
    initial_slots: list[int]
    final_slots: list[int]
    best_slots: list[int]
    history: list[StepRecord] = field(default_factory=list)
    trajectory: list[list[int]] = field(default_factory=list)  # slot_of_cell per step

    @property
    def improvement_pct(self) -> float:
        if self.initial_hpwl == 0:
            return 0.0
        return 100.0 * (self.initial_hpwl - self.final_hpwl) / self.initial_hpwl

    @property
    def us_per_move(self) -> float:
        return 1e6 * self.execution_time_sec / self.total_iterations if self.total_iterations else 0.0


def anneal(
    netlist: Netlist,
    grid: Grid,
    schedule: CoolingSchedule,
    params: AnnealParams,
    rng: random.Random,
    initial_slots: Sequence[int] | None = None,
) -> AnnealResult:
    num_cells = netlist.num_cells
    num_slots = grid.num_slots
    if num_slots < 2:
        raise ValueError("grid needs at least 2 slots")
    placement = Placement.random(num_cells, grid, rng) if initial_slots is None else Placement(grid, initial_slots)
    if placement.num_cells != num_cells:
        raise ValueError("initial placement does not match the netlist")
    start_slots = list(placement.slot_of_cell)
    evaluator = IncrementalHPWL(netlist, placement)
    initial_hpwl = evaluator.total
    moves_per_temp = params.moves_per_cell * num_cells

    T0 = params.T0
    if T0 is None:
        T0 = estimate_initial_temperature(
            evaluator, placement, rng, params.t0_samples, params.target_acceptance
        )
    schedule = schedule.bind(T0, params.T_min, moves_per_temp)
    quench = schedule.is_quench
    max_moves = params.max_moves if params.max_moves is not None else schedule.move_budget
    if quench and max_moves is None:
        raise ValueError("quench schedule needs a move budget (max_moves or match_alpha)")
    # Quench runs a fixed budget for equal-effort comparison; frozen detection is SA-only.
    patience = None if quench else params.frozen_patience
    frozen_rate = params.frozen_uphill_rate
    T_stop = params.T_min * (1.0 - _T_MIN_TOLERANCE)
    T = 0.0 if quench else T0
    T_start = T

    delta_fn = evaluator.delta
    commit_fn = evaluator.commit
    slot_of_cell = placement.slot_of_cell
    rnd = rng.random
    exp = math.exp
    other_slots = num_slots - 1

    cost = initial_hpwl
    best = cost
    best_slots = start_slots[:]
    history: list[StepRecord] = []
    trajectory: list[list[int]] = []
    record_trajectory = params.record_trajectory
    iterations = 0
    accepted_total = 0
    step = 0
    frozen_steps = 0
    stop_reason = ""

    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    while True:
        n_moves = moves_per_temp if max_moves is None else min(moves_per_temp, max_moves - iterations)
        best_at_step_start = best
        accepted = up_prop = up_acc = up_sum = 0
        c_sum = c_sq = 0
        for _ in range(n_moves):
            # Inlined moves.propose_move.
            a = int(rnd() * num_cells)
            t = int(rnd() * other_slots)
            if t >= slot_of_cell[a]:
                t += 1
            d = delta_fn(a, t)
            if d > 0:
                up_prop += 1
                up_sum += d
                if T <= 0.0 or rnd() >= exp(-d / T):
                    c_sum += cost
                    c_sq += cost * cost
                    continue
                up_acc += 1
            commit_fn()
            accepted += 1
            cost += d
            if cost < best:
                best = cost
                best_slots = slot_of_cell[:]
            c_sum += cost
            c_sq += cost * cost
        iterations += n_moves
        accepted_total += accepted

        if params.validate:
            full = evaluator.recompute()
            if not full == evaluator.total == cost:
                raise AssertionError(
                    f"HPWL drift at step {step}: full={full} cached={evaluator.total} loop={cost}"
                )
            placement.validate()

        if params.record_history:
            history.append(
                make_step_record(
                    step=step,
                    iteration=iterations,
                    T=T,
                    cost=cost,
                    best_cost=best,
                    moves=n_moves,
                    accepted=accepted,
                    uphill_proposed=up_prop,
                    uphill_accepted=up_acc,
                    uphill_delta_sum=up_sum,
                    cost_sum=c_sum,
                    cost_sq_sum=c_sq,
                )
            )
        if record_trajectory:
            trajectory.append(slot_of_cell[:])
        step += 1

        if max_moves is not None and iterations >= max_moves:
            stop_reason = "move_budget"
            break
        if patience is not None:
            uphill_rate = up_acc / up_prop if up_prop else 0.0
            if uphill_rate < frozen_rate and best == best_at_step_start:
                frozen_steps += 1
            else:
                frozen_steps = 0
            if frozen_steps >= patience:
                stop_reason = "frozen"
                break
        if quench:
            continue
        T_next = schedule.next_temperature(T)
        if T_next < T_stop:
            stop_reason = "t_min"
            break
        T = T_next

    execution_time = time.perf_counter() - wall_start
    cpu_time = time.process_time() - cpu_start

    if params.validate and total_hpwl(netlist, placement) != cost:
        raise AssertionError("final HPWL mismatch")

    return AnnealResult(
        schedule=schedule.describe(),
        T0=T_start,
        final_T=T,
        initial_hpwl=initial_hpwl,
        final_hpwl=cost,
        best_hpwl=best,
        total_iterations=iterations,
        accepted_moves=accepted_total,
        temperature_steps=step,
        moves_per_temp=moves_per_temp,
        stop_reason=stop_reason,
        execution_time_sec=execution_time,
        cpu_time_sec=cpu_time,
        initial_slots=start_slots,
        final_slots=list(slot_of_cell),
        best_slots=best_slots,
        history=history,
        trajectory=trajectory,
    )
