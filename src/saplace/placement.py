"""2D slot grid and the mutable cell <-> slot assignment."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Grid:
    rows: int
    cols: int
    slot_x: tuple[int, ...] = field(init=False, repr=False, compare=False)
    slot_y: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("grid must have at least one row and column")
        n = self.rows * self.cols
        object.__setattr__(self, "slot_x", tuple(s % self.cols for s in range(n)))
        object.__setattr__(self, "slot_y", tuple(s // self.cols for s in range(n)))

    @property
    def num_slots(self) -> int:
        return self.rows * self.cols

    def slot(self, x: int, y: int) -> int:
        return y * self.cols + x

    @classmethod
    def for_cells(cls, num_cells: int, utilization: float = 0.8, aspect_ratio: float = 1.0) -> Grid:
        """Smallest near-square grid with at most `utilization` of its slots occupied.

        aspect_ratio = cols / rows.
        """
        if not 0.0 < utilization <= 1.0:
            raise ValueError("utilization must be in (0, 1]")
        if aspect_ratio <= 0.0:
            raise ValueError("aspect_ratio must be > 0")
        slots_needed = math.ceil(num_cells / utilization)
        cols = max(1, math.ceil(math.sqrt(slots_needed * aspect_ratio)))
        rows = max(1, math.ceil(slots_needed / cols))
        return cls(rows, cols)


class Placement:
    """Bidirectional cell <-> slot maps plus cached cell coordinates (cx, cy)."""

    __slots__ = ("grid", "slot_of_cell", "cell_at_slot", "cx", "cy")

    def __init__(self, grid: Grid, slot_of_cell: Sequence[int]) -> None:
        self.grid = grid
        self.slot_of_cell = [int(s) for s in slot_of_cell]
        self.cell_at_slot = [-1] * grid.num_slots
        for cell, s in enumerate(self.slot_of_cell):
            if not 0 <= s < grid.num_slots:
                raise ValueError(f"cell {cell} placed on invalid slot {s}")
            if self.cell_at_slot[s] != -1:
                raise ValueError(f"slot {s} is occupied twice")
            self.cell_at_slot[s] = cell
        self.cx = [grid.slot_x[s] for s in self.slot_of_cell]
        self.cy = [grid.slot_y[s] for s in self.slot_of_cell]

    @classmethod
    def random(cls, num_cells: int, grid: Grid, rng: random.Random) -> Placement:
        if num_cells > grid.num_slots:
            raise ValueError(f"{num_cells} cells do not fit on {grid.num_slots} slots")
        return cls(grid, rng.sample(range(grid.num_slots), num_cells))

    @property
    def num_cells(self) -> int:
        return len(self.slot_of_cell)

    def move(self, a: int, target: int) -> None:
        """Move cell `a` to `target`; an occupant of `target` is swapped into a's old slot."""
        grid = self.grid
        source = self.slot_of_cell[a]
        b = self.cell_at_slot[target]
        self.cell_at_slot[target] = a
        self.slot_of_cell[a] = target
        self.cx[a] = grid.slot_x[target]
        self.cy[a] = grid.slot_y[target]
        self.cell_at_slot[source] = b
        if b >= 0:
            self.slot_of_cell[b] = source
            self.cx[b] = grid.slot_x[source]
            self.cy[b] = grid.slot_y[source]

    def validate(self) -> None:
        for cell, s in enumerate(self.slot_of_cell):
            assert self.cell_at_slot[s] == cell, f"maps disagree for cell {cell}"
            assert self.cx[cell] == self.grid.slot_x[s] and self.cy[cell] == self.grid.slot_y[s]
        assert sum(1 for c in self.cell_at_slot if c >= 0) == self.num_cells
