"""Batch experiment runner: N runs per variant, incremental CSV export, resumable."""

from __future__ import annotations

import os
import random
import shutil
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import yaml

from .annealer import anneal
from .config import ExperimentConfig, VariantSpec
from .generator import planted_slots
from .hpwl import total_hpwl
from .netlist import Netlist
from .placement import Placement
from .seeding import run_seed
from .storage import (
    CsvAppender,
    consolidate_csv,
    read_csv_rows,
    read_json,
    system_metadata,
    timestamp,
    write_csv,
    write_json,
)
from .telemetry import HISTORY_FIELDS, transition_by_acceptance, transition_by_specific_heat

RUN_FIELDS = (
    "experiment_name",
    "variant_id",
    "variant_label",
    "run_id",
    "circuit_index",
    "netlist_seed",
    "seed",
    "schedule_kind",
    "schedule",
    "alpha",
    "T0_config",
    "T0",
    "T_min",
    "moves_per_cell",
    "moves_per_temp",
    "num_cells",
    "num_nets",
    "density",
    "avg_net_degree",
    "grid_rows",
    "grid_cols",
    "utilization",
    "netlist_hash",
    "initial_hpwl",
    "final_hpwl",
    "best_hpwl",
    "improvement_pct",
    "reference_hpwl",
    "reference_ratio",
    "execution_time_sec",
    "cpu_time_sec",
    "us_per_move",
    "total_iterations",
    "accepted_moves",
    "temperature_steps",
    "final_T",
    "stop_reason",
    "T_transition_accept",
    "T_transition_heat",
)
HISTORY_COLUMNS = ("variant_id", "run_id", *HISTORY_FIELDS)
PARTS_DIR = "_parts"
HISTORY_FILE = "history.csv.gz"
LATEST_FILE = "LATEST"


@dataclass(frozen=True)
class RunTask:
    experiment: str
    variant: VariantSpec
    run_id: int
    seed: int
    netlist: Netlist
    transition_threshold: float
    circuit_index: int = 0
    snapshot_frames: int = 0


def frame_indices(num_steps: int, max_frames: int) -> list[int]:
    """Evenly spaced step indices (first and last always included) for placement animations."""
    if num_steps <= max_frames:
        return list(range(num_steps))
    return sorted({round(i * (num_steps - 1) / (max_frames - 1)) for i in range(max_frames)})


@dataclass
class RunOutput:
    summary: dict
    history: list[dict]
    placement: dict


def execute_run(task: RunTask) -> RunOutput:
    v = task.variant
    netlist = task.netlist
    grid = v.grid.build(netlist.num_cells)
    rng = random.Random(task.seed)
    params = v.anneal.to_params(record_trajectory=task.snapshot_frames > 0)
    result = anneal(netlist, grid, v.schedule.build(), params, rng)

    temps = [r.T for r in result.history]
    rates = [r.uphill_accept_rate for r in result.history]
    heats = [r.specific_heat for r in result.history]
    t_accept = transition_by_acceptance(temps, rates, task.transition_threshold)
    t_heat = transition_by_specific_heat(temps, heats, rates)

    reference = None
    if v.netlist.locality > 0:
        slots = planted_slots(netlist.num_cells, grid)
        if slots is not None:
            reference = total_hpwl(netlist, Placement(grid, slots))

    summary = {
        "experiment_name": task.experiment,
        "variant_id": v.id,
        "variant_label": v.label,
        "run_id": task.run_id,
        "circuit_index": task.circuit_index,
        "netlist_seed": netlist.seed,
        "seed": task.seed,
        "schedule_kind": v.schedule.kind,
        "schedule": result.schedule,
        "alpha": v.schedule.alpha,
        "T0_config": v.anneal.T0,
        "T0": result.T0,
        "T_min": v.anneal.T_min,
        "moves_per_cell": v.anneal.moves_per_cell,
        "moves_per_temp": result.moves_per_temp,
        "num_cells": netlist.num_cells,
        "num_nets": netlist.num_nets,
        "density": netlist.density,
        "avg_net_degree": netlist.avg_net_degree,
        "grid_rows": grid.rows,
        "grid_cols": grid.cols,
        "utilization": netlist.num_cells / grid.num_slots,
        "netlist_hash": netlist.fingerprint(),
        "initial_hpwl": result.initial_hpwl,
        "final_hpwl": result.final_hpwl,
        "best_hpwl": result.best_hpwl,
        "improvement_pct": result.improvement_pct,
        "reference_hpwl": reference,
        "reference_ratio": result.final_hpwl / reference if reference else None,
        "execution_time_sec": result.execution_time_sec,
        "cpu_time_sec": result.cpu_time_sec,
        "us_per_move": result.us_per_move,
        "total_iterations": result.total_iterations,
        "accepted_moves": result.accepted_moves,
        "temperature_steps": result.temperature_steps,
        "final_T": result.final_T,
        "stop_reason": result.stop_reason,
        "T_transition_accept": t_accept,
        "T_transition_heat": t_heat,
    }
    history = [{"variant_id": v.id, "run_id": task.run_id, **r.as_dict()} for r in result.history]
    placement = {
        "variant_id": v.id,
        "run_id": task.run_id,
        "circuit_index": task.circuit_index,
        "netlist_hash": netlist.fingerprint(),
        "rows": grid.rows,
        "cols": grid.cols,
        "initial_hpwl": result.initial_hpwl,
        "final_hpwl": result.final_hpwl,
        "best_hpwl": result.best_hpwl,
        "initial_slots": result.initial_slots,
        "final_slots": result.final_slots,
        "best_slots": result.best_slots,
    }
    if result.trajectory:
        placement["frames"] = [
            {
                "step": result.history[i].step,
                "iteration": result.history[i].iteration,
                "T": result.history[i].T,
                "cost": result.history[i].cost,
                "best_cost": result.history[i].best_cost,
                "slots": result.trajectory[i],
            }
            for i in frame_indices(len(result.trajectory), task.snapshot_frames)
        ]
    return RunOutput(summary, history, placement)


def build_tasks(
    config: ExperimentConfig, netlists: dict, skip: set[tuple[str, int]] = frozenset()
) -> list[RunTask]:
    # Run-major interleaving so slow drift (thermal throttling, background load) hits all
    # variants evenly instead of biasing whichever variant runs last.
    tasks = []
    for run_id in range(config.runs_per_variant):
        for v in config.variants:
            if (v.id, run_id) in skip:
                continue
            tasks.append(
                RunTask(
                    experiment=config.name,
                    variant=v,
                    run_id=run_id,
                    seed=run_seed(config.base_seed, v.id, run_id),
                    netlist=netlists[config.netlist_spec(v, run_id)],
                    transition_threshold=config.analysis.transition_threshold,
                    circuit_index=config.circuit_of(run_id)[0],
                    snapshot_frames=config.snapshot_frames if config.record_trajectory else 0,
                )
            )
    return tasks


def _iterate(tasks: list[RunTask], jobs: int) -> Iterator[RunOutput]:
    if jobs <= 1:
        for task in tasks:
            yield execute_run(task)
        return
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(execute_run, t) for t in tasks]
        for fut in as_completed(futures):
            yield fut.result()


def _run_name(variant_id: str, run_id: int) -> str:
    return f"{variant_id}__run{run_id:03d}"


def effective_jobs(config: ExperimentConfig, jobs: int | None) -> int:
    if config.timing_mode == "exclusive":
        return 1
    return max(1, jobs or config.jobs or os.cpu_count() or 1)


def run_experiment(
    config: ExperimentConfig,
    results_root: str | Path = "results",
    *,
    jobs: int | None = None,
    resume: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Execute all runs of `config`; returns the result directory."""
    if resume is not None:
        out_dir = Path(resume)
        if (out_dir / HISTORY_FILE).exists():
            raise RuntimeError(f"{out_dir} is already complete")
        if not (out_dir / "config.yaml").exists():
            raise FileNotFoundError(f"{out_dir} is not a result directory")
        runs_csv = out_dir / "runs.csv"
        done = {(r["variant_id"], int(r["run_id"])) for r in read_csv_rows(runs_csv)} if runs_csv.exists() else set()
        metadata = read_json(out_dir / "metadata.json")
        metadata.setdefault("resumed_at", []).append(timestamp())
    else:
        out_dir = Path(results_root) / config.name / timestamp()
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "config.yaml").write_text(
            yaml.safe_dump(config.raw, sort_keys=False), encoding="utf-8"
        )
        done = set()
        metadata = {"experiment": config.name, "started_at": timestamp(), **system_metadata()}

    (out_dir / PARTS_DIR).mkdir(exist_ok=True)
    if config.save_placements:
        (out_dir / "placements").mkdir(exist_ok=True)
    (out_dir / "netlists").mkdir(exist_ok=True)

    netlists: dict = {}
    for v in config.variants:
        for c in range(config.num_circuits):
            spec = config.netlist_spec(v, c * config.runs)
            if spec not in netlists:
                nl = spec.build()
                netlists[spec] = nl
                nl.save(out_dir / "netlists" / f"{nl.fingerprint()}.json")

    n_jobs = effective_jobs(config, jobs)
    tasks = build_tasks(config, netlists, done)
    total = config.runs_per_variant * len(config.variants)
    metadata.update(
        status="running",
        jobs=n_jobs,
        timing_mode=config.timing_mode,
        runs_per_variant=config.runs_per_variant,
        circuit_seeds=config.circuit_seeds,
        netlists={
            nl.fingerprint(): {
                "name": nl.name,
                "num_cells": nl.num_cells,
                "num_nets": nl.num_nets,
                "density": nl.density,
                "avg_net_degree": nl.avg_net_degree,
            }
            for nl in netlists.values()
        },
    )
    write_json(out_dir / "metadata.json", metadata)
    log(f"{config.name}: {len(tasks)} runs to do ({total - len(tasks)} already done), "
        f"jobs={n_jobs}, output={out_dir}")

    wall_start = time.perf_counter()
    finished = total - len(tasks)
    with CsvAppender(out_dir / "runs.csv", RUN_FIELDS) as runs_csv:
        for output in _iterate(tasks, n_jobs):
            s = output.summary
            name = _run_name(s["variant_id"], s["run_id"])
            # History and placement are written before the summary row, so a run listed in
            # runs.csv is always complete when resuming.
            write_csv(out_dir / PARTS_DIR / f"{name}.csv", HISTORY_COLUMNS, output.history)
            if config.save_placements:
                write_json(out_dir / "placements" / f"{name}.json", output.placement)
            runs_csv.write(s)
            finished += 1
            log(f"[{finished}/{total}] {s['variant_id']} run {s['run_id']}: "
                f"HPWL {s['initial_hpwl']} -> {s['final_hpwl']} "
                f"({s['execution_time_sec']:.2f}s, {s['total_iterations']} moves, {s['stop_reason']})")

    finalize(out_dir, config)
    metadata.update(
        status="complete",
        finished_at=timestamp(),
        session_wall_time_sec=time.perf_counter() - wall_start,
    )
    write_json(out_dir / "metadata.json", metadata)
    (Path(out_dir).parent / LATEST_FILE).write_text(out_dir.name, encoding="utf-8")
    log(f"done: {out_dir}")
    return out_dir


def finalize(out_dir: Path, config: ExperimentConfig) -> None:
    """Merge per-run history parts (in variant/run order) into history.csv.gz."""
    parts_dir = out_dir / PARTS_DIR
    ordered = [
        parts_dir / f"{_run_name(v.id, r)}.csv"
        for v in config.variants
        for r in range(config.runs_per_variant)
    ]
    missing = [p.name for p in ordered if not p.exists()]
    if missing:
        raise RuntimeError(f"cannot finalize, missing history parts: {missing[:5]}...")
    consolidate_csv(ordered, out_dir / HISTORY_FILE)
    shutil.rmtree(parts_dir)


def execute_single(config: ExperimentConfig, variant_id: str, run_id: int) -> tuple[RunOutput, Netlist]:
    """Run one (variant, run_id) exactly as the batch runner would, without writing files."""
    v = config.variant(variant_id)
    if not 0 <= run_id < config.runs_per_variant:
        raise ValueError(f"run_id must be in [0, {config.runs_per_variant})")
    netlist = config.netlist_spec(v, run_id).build()
    task = RunTask(
        experiment=config.name,
        variant=v,
        run_id=run_id,
        seed=run_seed(config.base_seed, v.id, run_id),
        netlist=netlist,
        transition_threshold=config.analysis.transition_threshold,
        circuit_index=config.circuit_of(run_id)[0],
    )
    return execute_run(task), netlist


def planned_runs(config: ExperimentConfig) -> Iterable[tuple[VariantSpec, Netlist]]:
    """Each variant with its first circuit (used by `saplace info`)."""
    built: dict = {}
    for v in config.variants:
        spec = config.netlist_spec(v, 0)
        if spec not in built:
            built[spec] = spec.build()
        yield v, built[spec]
