"""Immutable netlist: cells are integer ids 0..num_cells-1, nets are tuples of cell ids."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Netlist:
    num_cells: int
    nets: tuple[tuple[int, ...], ...]
    name: str = ""
    seed: int | None = None
    # Reverse index cell -> nets, derived once so the annealer never searches nets.
    cell_nets: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.num_cells < 1:
            raise ValueError("num_cells must be >= 1")
        nets = tuple(tuple(int(c) for c in pins) for pins in self.nets)
        object.__setattr__(self, "nets", nets)
        buckets: list[list[int]] = [[] for _ in range(self.num_cells)]
        for n, pins in enumerate(nets):
            if len(pins) < 2:
                raise ValueError(f"net {n} has fewer than 2 pins")
            if len(set(pins)) != len(pins):
                raise ValueError(f"net {n} contains a cell more than once")
            for c in pins:
                if not 0 <= c < self.num_cells:
                    raise ValueError(f"net {n} references unknown cell {c}")
                buckets[c].append(n)
        object.__setattr__(self, "cell_nets", tuple(tuple(b) for b in buckets))

    @property
    def num_nets(self) -> int:
        return len(self.nets)

    @property
    def num_pins(self) -> int:
        return sum(len(p) for p in self.nets)

    @property
    def density(self) -> float:
        """Nets per cell - the interconnection density used for RQ2."""
        return self.num_nets / self.num_cells

    @property
    def avg_net_degree(self) -> float:
        return self.num_pins / self.num_nets if self.nets else 0.0

    @property
    def avg_cell_degree(self) -> float:
        return self.num_pins / self.num_cells

    def unconnected_cells(self) -> list[int]:
        return [c for c, nets in enumerate(self.cell_nets) if not nets]

    def fingerprint(self) -> str:
        payload = json.dumps([self.num_cells, self.nets], separators=(",", ":"))
        return hashlib.sha1(payload.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "seed": self.seed,
            "num_cells": self.num_cells,
            "num_nets": self.num_nets,
            "fingerprint": self.fingerprint(),
            "nets": [list(p) for p in self.nets],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Netlist:
        return cls(
            num_cells=int(data["num_cells"]),
            nets=tuple(tuple(p) for p in data["nets"]),
            name=data.get("name", ""),
            seed=data.get("seed"),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Netlist:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
