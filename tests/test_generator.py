import random
import statistics

import pytest

from saplace.generator import generate_netlist, planted_slots
from saplace.hpwl import total_hpwl
from saplace.netlist import Netlist
from saplace.placement import Grid, Placement


def test_deterministic():
    a = generate_netlist(100, 150, seed=7)
    b = generate_netlist(100, 150, seed=7)
    c = generate_netlist(100, 150, seed=8)
    assert a.nets == b.nets and a.fingerprint() == b.fingerprint()
    assert a.nets != c.nets


@pytest.mark.parametrize("locality", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(("cells", "nets"), [(25, 38), (100, 50), (100, 500), (500, 750)])
def test_structure(cells, nets, locality):
    nl = generate_netlist(cells, nets, min_degree=2, max_degree=5, locality=locality, seed=1)
    assert nl == generate_netlist(cells, nets, min_degree=2, max_degree=5, locality=locality, seed=1)
    assert nl.num_cells == cells and nl.num_nets == nets
    assert nl.unconnected_cells() == []
    for pins in nl.nets:
        assert 2 <= len(pins) <= 5
        assert len(set(pins)) == len(pins)


def test_impossible_coverage_rejected():
    with pytest.raises(ValueError):
        generate_netlist(100, 10, max_degree=5)


def test_round_trip(tmp_path):
    nl = generate_netlist(30, 40, seed=2)
    nl.save(tmp_path / "n.json")
    assert Netlist.load(tmp_path / "n.json") == nl


def test_locality_planted_layout_is_good():
    nl = generate_netlist(100, 150, locality=1.0, seed=5)
    grid = Grid.for_cells(100, 0.8)
    slots = planted_slots(100, grid)
    assert slots is not None
    planted = total_hpwl(nl, Placement(grid, slots))
    rng = random.Random(0)
    rand = statistics.mean(total_hpwl(nl, Placement.random(100, grid, rng)) for _ in range(20))
    assert planted < 0.4 * rand
