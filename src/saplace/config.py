"""Experiment configuration: YAML -> validated frozen dataclasses.

YAML layout:
    name, description, runs, base_seed, jobs, timing_mode, save_placements, snapshot_frames
    circuit_seeds: [..]   optional; every variant is run `runs` times on each of these circuits
    analysis: {transition_threshold, exploration_progress, plots: [...]}
    defaults: {netlist: {...}, grid: {...}, anneal: {...}, schedule: {...}}
    variants: [{id, label, netlist?, grid?, anneal?, schedule?}, ...]
Each variant section is merged over the corresponding `defaults` section.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from .annealer import AnnealParams
from .generator import generate_netlist
from .netlist import Netlist
from .placement import Grid
from .schedules import CoolingSchedule, make_schedule

SECTIONS = ("netlist", "grid", "anneal", "schedule")
PLOT_NAMES = (
    "convergence",
    "convergence_T",
    "acceptance",
    "wasted_exploration",
    "quality_runtime",
    "pareto",
    "density",
    "scaling",
    "placement",
    "generalization",
    "reference_gap",
)
TIMING_MODES = ("shared", "exclusive")
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]+$")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class NetlistSpec:
    num_cells: int
    num_nets: int
    min_degree: int = 2
    max_degree: int = 5
    degree_p: float = 0.5
    locality: float = 0.0
    seed: int = 42

    def build(self) -> Netlist:
        return generate_netlist(
            self.num_cells,
            self.num_nets,
            min_degree=self.min_degree,
            max_degree=self.max_degree,
            degree_p=self.degree_p,
            locality=self.locality,
            seed=self.seed,
        )


@dataclass(frozen=True)
class GridSpec:
    utilization: float = 0.8
    aspect_ratio: float = 1.0

    def build(self, num_cells: int) -> Grid:
        return Grid.for_cells(num_cells, self.utilization, self.aspect_ratio)


@dataclass(frozen=True)
class AnnealSpec:
    T0: float | str = 1000.0  # number or "auto"
    T_min: float = 0.01
    moves_per_cell: int = 10
    max_moves: int | None = None
    frozen_uphill_rate: float = 0.005
    frozen_patience: int | None = None  # off: every schedule runs to T_min (see D5)
    target_acceptance: float = 0.9
    t0_samples: int = 500
    validate: bool = False

    @property
    def auto_T0(self) -> bool:
        return isinstance(self.T0, str)

    def to_params(self, record_history: bool = True, record_trajectory: bool = False) -> AnnealParams:
        return AnnealParams(
            T0=None if self.auto_T0 else float(self.T0),
            T_min=float(self.T_min),
            moves_per_cell=int(self.moves_per_cell),
            max_moves=self.max_moves,
            frozen_uphill_rate=float(self.frozen_uphill_rate),
            frozen_patience=self.frozen_patience,
            target_acceptance=float(self.target_acceptance),
            t0_samples=int(self.t0_samples),
            validate=bool(self.validate),
            record_history=record_history,
            record_trajectory=record_trajectory,
        )


@dataclass(frozen=True)
class ScheduleSpec:
    kind: str = "exponential"
    alpha: float | None = None
    c: float | None = None
    match_alpha: float | None = None
    max_moves: int | None = None

    def build(self) -> CoolingSchedule:
        return make_schedule(
            self.kind,
            alpha=self.alpha,
            c=self.c,
            match_alpha=self.match_alpha,
            max_moves=self.max_moves,
        )


@dataclass(frozen=True)
class VariantSpec:
    id: str
    label: str
    netlist: NetlistSpec
    grid: GridSpec
    anneal: AnnealSpec
    schedule: ScheduleSpec


@dataclass(frozen=True)
class AnalysisSpec:
    transition_threshold: float = 0.1
    exploration_progress: float = 0.1
    plots: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    runs: int
    base_seed: int
    jobs: int | None
    timing_mode: str
    save_placements: bool
    analysis: AnalysisSpec
    variants: tuple[VariantSpec, ...]
    raw: dict
    circuit_seeds: tuple[int, ...] | None = None
    snapshot_frames: int = 150  # placement frames kept per run for animations; 0 disables

    @property
    def record_trajectory(self) -> bool:
        return self.save_placements and self.snapshot_frames > 0

    @property
    def num_circuits(self) -> int:
        return len(self.circuit_seeds) if self.circuit_seeds else 1

    @property
    def runs_per_variant(self) -> int:
        return self.runs * self.num_circuits

    def circuit_of(self, run_id: int) -> tuple[int, int | None]:
        """(circuit index, netlist seed override) of a run; run ids are unique across circuits."""
        idx = run_id // self.runs
        return idx, self.circuit_seeds[idx] if self.circuit_seeds else None

    def netlist_spec(self, variant: VariantSpec, run_id: int) -> NetlistSpec:
        _, seed = self.circuit_of(run_id)
        return variant.netlist if seed is None else replace(variant.netlist, seed=seed)

    def variant(self, variant_id: str) -> VariantSpec:
        for v in self.variants:
            if v.id == variant_id:
                return v
        raise KeyError(f"unknown variant {variant_id!r}; available: {[v.id for v in self.variants]}")

    def with_runs(self, runs: int) -> ExperimentConfig:
        raw = copy.deepcopy(self.raw)
        raw["runs"] = runs
        return parse_config(raw)


def _make(cls: type, data: dict[str, Any], where: str):
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}; allowed {sorted(allowed)}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _validate_variant(v: VariantSpec) -> None:
    where = f"variant {v.id!r}"
    if isinstance(v.anneal.T0, str) and v.anneal.T0 != "auto":
        raise ConfigError(f"{where}: anneal.T0 must be a number or 'auto'")
    try:
        v.anneal.to_params()
        v.schedule.build()
        v.grid.build(v.netlist.num_cells)
    except ValueError as exc:
        raise ConfigError(f"{where}: {exc}") from exc
    if v.grid.build(v.netlist.num_cells).num_slots < 2:
        raise ConfigError(f"{where}: grid needs at least 2 slots")


def parse_config(raw: dict[str, Any]) -> ExperimentConfig:
    raw = copy.deepcopy(raw)
    top = {
        "name", "description", "runs", "base_seed", "jobs", "timing_mode",
        "save_placements", "snapshot_frames", "analysis", "defaults", "variants", "circuit_seeds",
    }
    unknown = set(raw) - top
    if unknown:
        raise ConfigError(f"unknown top-level keys {sorted(unknown)}")
    if "name" not in raw or not _ID_PATTERN.match(str(raw["name"])):
        raise ConfigError("'name' is required and may only contain letters, digits, '_', '-', '.'")

    defaults = raw.get("defaults") or {}
    if set(defaults) - set(SECTIONS):
        raise ConfigError(f"defaults: unknown sections {sorted(set(defaults) - set(SECTIONS))}")

    variants = []
    seen = set()
    for i, v in enumerate(raw.get("variants") or []):
        vid = str(v.get("id", ""))
        if not _ID_PATTERN.match(vid):
            raise ConfigError(f"variant #{i}: invalid or missing id {vid!r}")
        if vid in seen:
            raise ConfigError(f"duplicate variant id {vid!r}")
        seen.add(vid)
        extra = set(v) - {"id", "label", *SECTIONS}
        if extra:
            raise ConfigError(f"variant {vid!r}: unknown keys {sorted(extra)}")
        merged = {s: {**(defaults.get(s) or {}), **(v.get(s) or {})} for s in SECTIONS}
        if "num_cells" not in merged["netlist"] or "num_nets" not in merged["netlist"]:
            raise ConfigError(f"variant {vid!r}: netlist.num_cells and netlist.num_nets are required")
        spec = VariantSpec(
            id=vid,
            label=str(v.get("label", vid)),
            netlist=_make(NetlistSpec, merged["netlist"], f"variant {vid!r} netlist"),
            grid=_make(GridSpec, merged["grid"], f"variant {vid!r} grid"),
            anneal=_make(AnnealSpec, merged["anneal"], f"variant {vid!r} anneal"),
            schedule=_make(ScheduleSpec, merged["schedule"], f"variant {vid!r} schedule"),
        )
        _validate_variant(spec)
        variants.append(spec)
    if not variants:
        raise ConfigError("at least one variant is required")

    analysis_raw = dict(raw.get("analysis") or {})
    analysis_raw["plots"] = tuple(analysis_raw.get("plots") or ())
    analysis = _make(AnalysisSpec, analysis_raw, "analysis")
    bad_plots = set(analysis.plots) - set(PLOT_NAMES)
    if bad_plots:
        raise ConfigError(f"analysis.plots: unknown {sorted(bad_plots)}; allowed {PLOT_NAMES}")

    runs = int(raw.get("runs", 20))
    if runs < 1:
        raise ConfigError("runs must be >= 1")
    timing_mode = raw.get("timing_mode", "shared")
    if timing_mode not in TIMING_MODES:
        raise ConfigError(f"timing_mode must be one of {TIMING_MODES}")
    jobs = raw.get("jobs")
    if jobs is not None and int(jobs) < 1:
        raise ConfigError("jobs must be >= 1")
    circuit_seeds = raw.get("circuit_seeds")
    if circuit_seeds is not None:
        if not isinstance(circuit_seeds, list) or not circuit_seeds:
            raise ConfigError("circuit_seeds must be a non-empty list of integers")
        circuit_seeds = tuple(int(s) for s in circuit_seeds)
        if len(set(circuit_seeds)) != len(circuit_seeds):
            raise ConfigError("circuit_seeds must be unique")
    snapshot_frames = int(raw.get("snapshot_frames", 150))
    if snapshot_frames != 0 and snapshot_frames < 2:
        raise ConfigError("snapshot_frames must be 0 (off) or >= 2")

    return ExperimentConfig(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        runs=runs,
        base_seed=int(raw.get("base_seed", 0)),
        jobs=None if jobs is None else int(jobs),
        timing_mode=timing_mode,
        save_placements=bool(raw.get("save_placements", True)),
        analysis=analysis,
        variants=tuple(variants),
        raw=raw,
        circuit_seeds=circuit_seeds,
        snapshot_frames=snapshot_frames,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at top level")
    return parse_config(raw)
