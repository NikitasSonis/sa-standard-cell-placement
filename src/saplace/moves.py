"""Move proposal: pick a random cell and a random different slot (swap if occupied, move if empty)."""

from __future__ import annotations

from collections.abc import Callable, Sequence


def propose_move(
    rnd: Callable[[], float], num_cells: int, num_slots: int, slot_of_cell: Sequence[int]
) -> tuple[int, int]:
    """Return (cell, target_slot) with target_slot != current slot of cell.

    Uniform over all other slots, so swap vs. move-to-empty probability equals the
    occupied/empty slot ratio. The annealer inlines this logic for speed.
    """
    a = int(rnd() * num_cells)
    t = int(rnd() * (num_slots - 1))
    if t >= slot_of_cell[a]:
        t += 1
    return a, t
