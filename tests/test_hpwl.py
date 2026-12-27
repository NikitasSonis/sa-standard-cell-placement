import random

import pytest

from saplace.generator import generate_netlist
from saplace.hpwl import IncrementalHPWL, net_hpwl, total_hpwl
from saplace.moves import propose_move
from saplace.netlist import Netlist
from saplace.placement import Grid, Placement


def test_net_hpwl_hand_computed():
    cx = [0, 3, 1]
    cy = [0, 1, 4]
    assert net_hpwl((0, 1), cx, cy) == 3 + 1
    assert net_hpwl((0, 1, 2), cx, cy) == 3 + 4


def test_total_hpwl_small_grid():
    nl = Netlist(3, ((0, 1), (1, 2), (0, 1, 2)))
    grid = Grid(2, 2)
    pl = Placement(grid, [0, 1, 3])  # (0,0) (1,0) (1,1)
    assert total_hpwl(nl, pl) == 1 + 1 + 2


def test_swap_within_shared_net_is_free():
    nl = Netlist(2, ((0, 1),))
    pl = Placement(Grid(1, 3), [0, 2])
    ev = IncrementalHPWL(nl, pl)
    assert ev.total == 2
    assert ev.delta(0, 2) == 0  # swap
    assert ev.delta(0, 1) == -1  # move to empty slot


@pytest.mark.parametrize("utilization", [0.5, 0.8, 1.0])
def test_incremental_matches_full_recomputation(utilization):
    nl = generate_netlist(60, 150, max_degree=8, seed=3)
    grid = Grid.for_cells(60, utilization)
    rng = random.Random(1)
    pl = Placement.random(60, grid, rng)
    ev = IncrementalHPWL(nl, pl)
    for _ in range(4000):
        a, t = propose_move(rng.random, 60, grid.num_slots, pl.slot_of_cell)
        before = total_hpwl(nl, pl)
        d = ev.delta(a, t)
        assert total_hpwl(nl, pl) == before, "delta() must not change the placement"
        if rng.random() < 0.5:
            ev.commit()
            assert ev.total == total_hpwl(nl, pl) == before + d
    pl.validate()
    assert ev.net_cost == [net_hpwl(p, pl.cx, pl.cy) for p in nl.nets]
