import random

import pytest

from saplace.annealer import AnnealParams, anneal
from saplace.generator import generate_netlist
from saplace.hpwl import total_hpwl
from saplace.placement import Grid, Placement
from saplace.schedules import ExponentialSchedule, LinearSchedule, QuenchSchedule
from saplace.telemetry import transition_by_acceptance, transition_by_specific_heat

NL = generate_netlist(40, 60, seed=11)
GRID = Grid.for_cells(40, 0.8)
FAST = AnnealParams(T0=50.0, T_min=0.1, moves_per_cell=5, validate=True)


def test_improves_and_is_consistent():
    res = anneal(NL, GRID, ExponentialSchedule(0.85), FAST, random.Random(0))
    assert res.final_hpwl < res.initial_hpwl
    assert res.best_hpwl <= res.final_hpwl
    assert total_hpwl(NL, Placement(GRID, res.final_slots)) == res.final_hpwl
    assert total_hpwl(NL, Placement(GRID, res.best_slots)) == res.best_hpwl
    assert total_hpwl(NL, Placement(GRID, res.initial_slots)) == res.initial_hpwl
    assert res.total_iterations == sum(r.moves for r in res.history)
    assert res.stop_reason in {"t_min", "frozen"}


def test_deterministic_for_same_seed():
    a = anneal(NL, GRID, ExponentialSchedule(0.85), FAST, random.Random(42))
    b = anneal(NL, GRID, ExponentialSchedule(0.85), FAST, random.Random(42))
    assert a.final_slots == b.final_slots and a.final_hpwl == b.final_hpwl


def test_quench_never_accepts_uphill_and_respects_budget():
    params = AnnealParams(T0=50.0, T_min=0.1, moves_per_cell=5, max_moves=1234, validate=True)
    res = anneal(NL, GRID, QuenchSchedule(), params, random.Random(3))
    assert res.total_iterations == 1234
    assert res.stop_reason == "move_budget"
    assert all(r.uphill_accepted == 0 and r.T == 0.0 for r in res.history)
    costs = [r.cost for r in res.history]
    assert costs == sorted(costs, reverse=True)


def test_quench_without_budget_rejected():
    with pytest.raises(ValueError):
        anneal(NL, GRID, QuenchSchedule(), FAST, random.Random(0))


def test_linear_schedule_runs_to_t_min():
    params = AnnealParams(T0=20.0, T_min=0.5, moves_per_cell=2, frozen_patience=None)
    res = anneal(NL, GRID, LinearSchedule(match_alpha=0.8), params, random.Random(0))
    assert res.stop_reason == "t_min"
    temps = [r.T for r in res.history]
    assert temps[0] == 20.0 and temps == sorted(temps, reverse=True)
    assert temps[-1] == pytest.approx(0.5)


def test_auto_t0_hits_target_acceptance_roughly():
    params = AnnealParams(T0=None, T_min=0.1, moves_per_cell=10, target_acceptance=0.9)
    res = anneal(NL, GRID, ExponentialSchedule(0.9), params, random.Random(5))
    first = res.history[0]
    assert res.T0 > 0
    assert 0.75 < first.uphill_accept_rate <= 1.0


def test_transition_metrics():
    temps = [100, 10, 1, 0.1]
    rates = [0.9, 0.5, 0.05, 0.0]
    heats = [0.1, 2.0, 5.0, 100.0]
    assert transition_by_acceptance(temps, rates, 0.1) == 1
    # the T=0.1 peak is ignored because the system is frozen there
    assert transition_by_specific_heat(temps, heats, rates) == 1
