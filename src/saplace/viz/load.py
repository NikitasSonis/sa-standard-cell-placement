"""Load a result directory into pandas DataFrames."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..config import ExperimentConfig, load_config
from ..netlist import Netlist
from ..runner import HISTORY_FILE, LATEST_FILE, PARTS_DIR
from ..storage import read_json


@dataclass
class ExperimentResults:
    path: Path
    config: ExperimentConfig
    metadata: dict
    runs: pd.DataFrame
    history: pd.DataFrame
    _netlists: dict = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def variant_ids(self) -> list[str]:
        present = set(self.runs["variant_id"])
        return [v.id for v in self.config.variants if v.id in present]

    @property
    def labels(self) -> dict[str, str]:
        return {v.id: v.label for v in self.config.variants}

    def is_quench(self, variant_id: str) -> bool:
        return self.config.variant(variant_id).schedule.kind == "quench"

    def variant_runs(self, variant_id: str) -> pd.DataFrame:
        return self.runs[self.runs["variant_id"] == variant_id]

    def variant_history(self, variant_id: str) -> pd.DataFrame:
        return self.history[self.history["variant_id"] == variant_id]

    def median_run(self, variant_id: str, metric: str = "final_hpwl") -> int:
        """run_id of the (lower) median run - more representative than the best run."""
        df = self.variant_runs(variant_id).sort_values([metric, "run_id"])
        return int(df.iloc[(len(df) - 1) // 2]["run_id"])

    def netlist(self, netlist_hash: str) -> Netlist:
        if netlist_hash not in self._netlists:
            self._netlists[netlist_hash] = Netlist.load(self.path / "netlists" / f"{netlist_hash}.json")
        return self._netlists[netlist_hash]

    def placement(self, variant_id: str, run_id: int) -> dict | None:
        p = self.path / "placements" / f"{variant_id}__run{run_id:03d}.json"
        return read_json(p) if p.exists() else None


def resolve_results_dir(target: str | Path, results_root: str | Path = "results") -> Path:
    """Accepts a result directory, an experiment directory (uses LATEST) or an experiment name."""
    p = Path(target)
    for candidate in (p, Path(results_root) / p):
        if (candidate / "runs.csv").exists():
            return candidate
        latest = candidate / LATEST_FILE
        if latest.exists():
            return candidate / latest.read_text(encoding="utf-8").strip()
    raise FileNotFoundError(f"no results found for {target!r} (looked in {p} and {results_root})")


def discover_experiments(results_root: str | Path = "results") -> list[Path]:
    root = Path(results_root)
    if not root.exists():
        return []
    return sorted(d for d in root.iterdir() if (d / LATEST_FILE).exists())


def load_results(target: str | Path, results_root: str | Path = "results") -> ExperimentResults:
    path = resolve_results_dir(target, results_root)
    config = load_config(path / "config.yaml")
    meta_path = path / "metadata.json"
    metadata = read_json(meta_path) if meta_path.exists() else {}
    runs = pd.read_csv(path / "runs.csv", dtype={"netlist_hash": str})
    runs["final_hpwl_per_net"] = runs["final_hpwl"] / runs["num_nets"]
    runs["initial_hpwl_per_net"] = runs["initial_hpwl"] / runs["num_nets"]

    if (path / HISTORY_FILE).exists():
        history = pd.read_csv(path / HISTORY_FILE)
    elif (path / PARTS_DIR).exists():
        parts = sorted((path / PARTS_DIR).glob("*.csv"))
        history = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    else:
        history = pd.DataFrame()
    return ExperimentResults(path, config, metadata, runs, history)
