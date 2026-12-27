"""Half-perimeter wirelength: full evaluation and O(affected pins) incremental deltas."""

from __future__ import annotations

from collections.abc import Sequence

from .netlist import Netlist
from .placement import Placement


def net_hpwl(pins: Sequence[int], cx: Sequence[int], cy: Sequence[int]) -> int:
    xs = [cx[p] for p in pins]
    ys = [cy[p] for p in pins]
    return max(xs) - min(xs) + max(ys) - min(ys)


def total_hpwl(netlist: Netlist, placement: Placement) -> int:
    cx, cy = placement.cx, placement.cy
    return sum(net_hpwl(pins, cx, cy) for pins in netlist.nets)


class IncrementalHPWL:
    """Caches per-net HPWL and evaluates moves by re-measuring only the nets they touch.

    Usage: d = delta(a, target); optionally commit() to apply exactly that move.
    """

    def __init__(self, netlist: Netlist, placement: Placement) -> None:
        self._netlist = netlist
        self._placement = placement
        self._net_pins = netlist.nets
        self._cell_nets = netlist.cell_nets
        self._cell_net_sets = tuple(frozenset(n) for n in netlist.cell_nets)
        self._slot_x = placement.grid.slot_x
        self._slot_y = placement.grid.slot_y
        self.net_cost = [net_hpwl(p, placement.cx, placement.cy) for p in netlist.nets]
        self.total = sum(self.net_cost)
        self._pending: list[tuple[int, int]] = []
        self._pending_delta = 0
        self._pending_move: tuple[int, int] | None = None

    def delta(self, a: int, target: int) -> int:
        """Cost change of moving cell `a` to slot `target` (swap if occupied). No side effects."""
        pl = self._placement
        cx = pl.cx
        cy = pl.cy
        b = pl.cell_at_slot[target]
        ax = cx[a]
        ay = cy[a]
        tx = self._slot_x[target]
        ty = self._slot_y[target]
        if b >= 0:
            # Nets containing both a and b keep the same pin-position multiset under a swap.
            nets_b = self._cell_net_sets[b]
            nets_a = self._cell_net_sets[a]
            affected = [n for n in self._cell_nets[a] if n not in nets_b]
            affected += [n for n in self._cell_nets[b] if n not in nets_a]
            cx[b] = ax
            cy[b] = ay
        else:
            affected = self._cell_nets[a]
        cx[a] = tx
        cy[a] = ty

        net_pins = self._net_pins
        net_cost = self.net_cost
        pending = []
        delta = 0
        for n in affected:
            pins = net_pins[n]
            p = pins[0]
            xmin = xmax = cx[p]
            ymin = ymax = cy[p]
            for p in pins:
                x = cx[p]
                if x < xmin:
                    xmin = x
                elif x > xmax:
                    xmax = x
                y = cy[p]
                if y < ymin:
                    ymin = y
                elif y > ymax:
                    ymax = y
            c = xmax - xmin + ymax - ymin
            delta += c - net_cost[n]
            pending.append((n, c))

        cx[a] = ax
        cy[a] = ay
        if b >= 0:
            cx[b] = tx
            cy[b] = ty
        self._pending = pending
        self._pending_delta = delta
        self._pending_move = (a, target)
        return delta

    def commit(self) -> None:
        """Apply the move evaluated by the most recent delta() call."""
        net_cost = self.net_cost
        for n, c in self._pending:
            net_cost[n] = c
        self.total += self._pending_delta
        a, target = self._pending_move
        self._placement.move(a, target)
        self._pending = []
        self._pending_delta = 0
        self._pending_move = None

    def recompute(self) -> int:
        """Full recomputation, for validation."""
        return total_hpwl(self._netlist, self._placement)
