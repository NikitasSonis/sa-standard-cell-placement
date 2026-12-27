"""Seeded synthetic netlist generator."""

from __future__ import annotations

import math
import random

from .netlist import Netlist
from .placement import Grid

LOCALITY_RADIUS = 2


def degree_weights(min_degree: int, max_degree: int, p: float) -> list[float]:
    """Truncated geometric distribution over net degrees min_degree..max_degree."""
    return [(1.0 - p) ** k * p for k in range(max_degree - min_degree + 1)]


def planted_side(num_cells: int) -> int:
    return math.isqrt(num_cells - 1) + 1


def generate_netlist(
    num_cells: int,
    num_nets: int,
    *,
    min_degree: int = 2,
    max_degree: int = 5,
    degree_p: float = 0.5,
    locality: float = 0.0,
    seed: int = 0,
    name: str = "",
) -> Netlist:
    """Random netlist in which every cell is connected to at least one net.

    locality in [0, 1]: probability that a filler pin is drawn from the neighbourhood of the
    net's anchor cell in a hidden "planted" layout (cell i at (i % side, i // side)).
    """
    if num_cells < 2:
        raise ValueError("num_cells must be >= 2")
    if num_nets < 1:
        raise ValueError("num_nets must be >= 1")
    if min_degree < 2:
        raise ValueError("min_degree must be >= 2")
    if max_degree < min_degree:
        raise ValueError("max_degree must be >= min_degree")
    if min_degree > num_cells:
        raise ValueError("min_degree exceeds num_cells")
    if not 0.0 < degree_p <= 1.0:
        raise ValueError("degree_p must be in (0, 1]")
    if not 0.0 <= locality <= 1.0:
        raise ValueError("locality must be in [0, 1]")
    max_degree = min(max_degree, num_cells)
    if num_nets * max_degree < num_cells:
        raise ValueError(
            f"{num_nets} nets with at most {max_degree} pins cannot connect {num_cells} cells"
        )

    rng = random.Random(seed)
    degrees = rng.choices(
        range(min_degree, max_degree + 1),
        weights=degree_weights(min_degree, max_degree, degree_p),
        k=num_nets,
    )
    total = sum(degrees)
    while total < num_cells:
        i = rng.randrange(num_nets)
        if degrees[i] < max_degree:
            degrees[i] += 1
            total += 1

    side = planted_side(num_cells)
    if locality > 0.0:
        pins = _local_nets(rng, degrees, num_cells, locality, side)
    else:
        pins = _random_nets(rng, degrees, num_cells)

    return Netlist(
        num_cells=num_cells,
        nets=tuple(tuple(sorted(net)) for net in pins),
        name=name or f"syn_c{num_cells}_n{num_nets}_s{seed}",
        seed=seed,
    )


def _random_nets(rng: random.Random, degrees: list[int], num_cells: int) -> list[list[int]]:
    """Uniform random pins; coverage by assigning every cell to one random pin slot first."""
    total = sum(degrees)
    pins = [[-1] * d for d in degrees]
    owners = [(n, k) for n, d in enumerate(degrees) for k in range(d)]
    for cell, idx in enumerate(rng.sample(range(total), num_cells)):
        n, k = owners[idx]
        pins[n][k] = cell
    for net in pins:
        used = {c for c in net if c >= 0}
        for k, c in enumerate(net):
            if c < 0:
                c = _uniform_cell(rng, num_cells, used)
                net[k] = c
                used.add(c)
    return pins


def _local_nets(
    rng: random.Random, degrees: list[int], num_cells: int, locality: float, side: int
) -> list[list[int]]:
    """Nets grown around anchors in the planted layout; coverage is kept local as well.

    Anchors are taken from not-yet-connected cells, local pins prefer unconnected neighbours,
    and any cell still unconnected at the end replaces a duplicate pin of the closest net.
    """
    count = [0] * num_cells
    order = list(range(num_cells))
    rng.shuffle(order)
    cursor = 0

    def next_unconnected() -> int | None:
        nonlocal cursor
        while cursor < num_cells and count[order[cursor]]:
            cursor += 1
        return order[cursor] if cursor < num_cells else None

    nets = []
    for d in degrees:
        anchor = next_unconnected()
        if anchor is None:
            anchor = rng.randrange(num_cells)
        net, used = [anchor], {anchor}
        count[anchor] += 1
        while len(net) < d:
            if rng.random() < locality:
                c = _nearby_cell(rng, anchor, side, num_cells, used, count)
            else:
                c = next_unconnected()
                if c is None:
                    c = _uniform_cell(rng, num_cells, used)
            net.append(c)
            used.add(c)
            count[c] += 1
        nets.append(net)

    for c in range(num_cells):
        if count[c]:
            continue
        cx, cy = c % side, c // side
        best = None
        for ni, net in enumerate(nets):
            dist = max(abs(net[0] % side - cx), abs(net[0] // side - cy))
            if best is not None and dist >= best[0]:
                continue
            for k in range(len(net) - 1, -1, -1):
                if count[net[k]] >= 2:
                    best = (dist, ni, k)
                    break
        # total pins >= num_cells guarantees some cell is connected twice
        _, ni, k = best
        count[nets[ni][k]] -= 1
        nets[ni][k] = c
        count[c] = 1
    return nets


def _uniform_cell(rng: random.Random, num_cells: int, used: set[int]) -> int:
    while True:
        c = rng.randrange(num_cells)
        if c not in used:
            return c


def _nearby_cell(
    rng: random.Random, anchor: int, side: int, num_cells: int, used: set[int], count: list[int]
) -> int:
    """Random planted-layout neighbour of `anchor`, preferring cells not yet connected."""
    ax, ay = anchor % side, anchor // side
    fresh, seen = [], []
    for y in range(max(0, ay - LOCALITY_RADIUS), ay + LOCALITY_RADIUS + 1):
        for x in range(max(0, ax - LOCALITY_RADIUS), min(side, ax + LOCALITY_RADIUS + 1)):
            c = y * side + x
            if c < num_cells and c not in used:
                (seen if count[c] else fresh).append(c)
    if fresh:
        return rng.choice(fresh)
    if seen:
        return rng.choice(seen)
    return _uniform_cell(rng, num_cells, used)


def planted_slots(num_cells: int, grid: Grid) -> list[int] | None:
    """Slots of the hidden planted layout on `grid`, or None if it does not fit."""
    side = planted_side(num_cells)
    if side > grid.cols or math.ceil(num_cells / side) > grid.rows:
        return None
    return [grid.slot(i % side, i // side) for i in range(num_cells)]
