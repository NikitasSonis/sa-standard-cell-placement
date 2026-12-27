"""Export recorded runs for the interactive presentation website (``showcase/``).

Writes ``showcase/data.js`` (``window.SHOWCASE_DATA = {...}``) so the page also works when opened from disk.
Only the median run of each selected variant is exported, with its placement snapshots (frames) and
per-temperature-step history; netlists are stored once per circuit.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import math
import socketserver
import webbrowser
from functools import partial
from pathlib import Path

import pandas as pd

from .generator import planted_slots
from .placement import Grid
from .viz.load import ExperimentResults, load_results

DATA_FILE = "data.js"
AUTHOR = "Nikitas Sonis"
COURSE = "Seminar for Design Automation"


def _round_sig(x: float, digits: int = 4) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return round(x, digits - 1 - int(math.floor(math.log10(abs(x)))))


def _plain_label(label: str) -> str:
    return (label.replace("$\\alpha$", "α").replace("$T_0$", "T₀").replace("$\\chi_0$", "χ₀")
            .replace("$", ""))


class _Exporter:
    def __init__(self, results_root: str | Path) -> None:
        self.results_root = results_root
        self.experiments: dict[str, ExperimentResults] = {}
        self.circuits: dict[str, dict] = {}
        self.runs: dict[str, dict] = {}

    def experiment(self, name: str) -> ExperimentResults:
        if name not in self.experiments:
            self.experiments[name] = load_results(name, self.results_root)
        return self.experiments[name]

    def _circuit(self, res: ExperimentResults, netlist_hash: str, rows: int, cols: int, structured: bool) -> str:
        if netlist_hash not in self.circuits:
            nl = res.netlist(netlist_hash)
            planted = planted_slots(nl.num_cells, Grid(rows, cols)) if structured else None
            self.circuits[netlist_hash] = {
                "cells": nl.num_cells,
                "nets": [list(p) for p in nl.nets],
                "rows": rows,
                "cols": cols,
                "planted": planted,
            }
        return netlist_hash

    def variant_stats(self, res: ExperimentResults, variant_id: str) -> dict:
        df = res.variant_runs(variant_id)
        stats = {
            "final_mean": _round_sig(float(df["final_hpwl"].mean()), 5),
            "final_std": _round_sig(float(df["final_hpwl"].std()), 3),
            "final_best": int(df["final_hpwl"].min()),
            "time_mean": _round_sig(float(df["execution_time_sec"].mean()), 3),
            "moves": int(df["total_iterations"].median()),
            "Tstar": _round_sig(float(df["T_transition_accept"].median()), 3),
            "improvement_pct": _round_sig(float(df["improvement_pct"].mean()), 3),
            "runs": len(df),
        }
        if df["reference_hpwl"].notna().all():
            ratio = df["final_hpwl"] / df["reference_hpwl"]
            stats["ratio_median"] = _round_sig(float(ratio.median()), 3)
            stats["beats_reference"] = int((ratio < 1).sum())
        return stats

    def add_run(self, experiment: str, variant_id: str, key: str | None = None) -> str:
        res = self.experiment(experiment)
        run_id = res.median_run(variant_id)
        key = key or f"{experiment}/{variant_id}"
        row = res.runs[(res.runs["variant_id"] == variant_id) & (res.runs["run_id"] == run_id)].iloc[0]
        pl = res.placement(variant_id, run_id)
        if pl is None or not pl.get("frames"):
            raise FileNotFoundError(f"no placement frames for {experiment} {variant_id} run {run_id}")
        structured = bool(pd.notna(row["reference_hpwl"]))
        circuit = self._circuit(res, str(row["netlist_hash"]), int(pl["rows"]), int(pl["cols"]), structured)

        T0 = float(row["T0"])
        frames = [{"it": 0, "T": _round_sig(T0), "cost": int(pl["initial_hpwl"]), "slots": pl["initial_slots"]}]
        frames += [
            {"it": int(f["iteration"]), "T": _round_sig(float(f["T"])), "cost": int(f["cost"]), "slots": f["slots"]}
            for f in pl["frames"]
        ]

        h = res.history[(res.history["variant_id"] == variant_id) & (res.history["run_id"] == run_id)]
        h = h.sort_values("step")
        history = {
            "it": [int(v) for v in h["iteration"]],
            "T": [_round_sig(float(v)) for v in h["T"]],
            "cost": [_round_sig(float(v), 5) for v in h["cost_mean"]],
            "uphill": [_round_sig(float(v), 3) for v in h["uphill_accept_rate"].fillna(0.0)],
        }

        self.runs[key] = {
            "experiment": experiment,
            "variant": variant_id,
            "label": _plain_label(res.labels[variant_id]),
            "schedule": str(row["schedule"]),
            "alpha": _round_sig(float(row["alpha"])) if pd.notna(row["alpha"]) else None,
            "run_id": run_id,
            "circuit": circuit,
            "cells": int(row["num_cells"]),
            "nets": int(row["num_nets"]),
            "T0": _round_sig(T0),
            "T_min": _round_sig(float(row["T_min"])),
            "initial_hpwl": int(row["initial_hpwl"]),
            "final_hpwl": int(row["final_hpwl"]),
            "reference_hpwl": int(row["reference_hpwl"]) if structured else None,
            "total_iterations": int(row["total_iterations"]),
            "time_sec": _round_sig(float(row["execution_time_sec"]), 3),
            "stats": self.variant_stats(res, variant_id),
            "frames": frames,
            "history": history,
        }
        return key


def build_showcase_data(results_root: str | Path = "results") -> dict:
    ex = _Exporter(results_root)

    race = [ex.add_run("exp1_cooling", v) for v in ("linear", "exp_0.99", "exp_0.90", "exp_0.70", "greedy")]

    anneal = [
        {"group": "Exp. 1 - cooling schedules (N = 100, 150 nets)", "runs": race},
        {"group": "Exp. 2 - initial temperature (α = 0.95)",
         "runs": [ex.add_run("exp2_initial_temp", v) for v in ("T0_10", "T0_auto", "T0_1000", "T0_10000")]},
        {"group": "Exp. 3a - circuit size (α = 0.99)",
         "runs": [ex.add_run("exp3_scaling_a099", f"n{n}") for n in (25, 50, 100, 250, 500)]},
        {"group": "Exp. 3b - netlist density (N = 100, α = 0.99)",
         "runs": [ex.add_run("exp3_density_a099", v) for v in ("sparse_50", "medium_150", "dense_500")]},
    ]

    hidden = []
    for n in (25, 50, 100, 250, 500):
        slow = ex.add_run("exp4_reference_gap_a099", f"n{n}")
        fast = ex.add_run("exp4_reference_gap_a090", f"n{n}")
        hidden.append({"cells": n, "slow": slow, "fast": fast})

    return {
        "meta": {"author": AUTHOR, "course": COURSE,
                 "title": "Quality versus Runtime in Simulated Annealing Placement"},
        "circuits": ex.circuits,
        "runs": ex.runs,
        "groups": {"anneal": anneal, "race": race, "hidden": hidden, "playground_circuit": ex.runs[race[1]]["circuit"]},
    }


def export_showcase(out_dir: str | Path = "showcase", results_root: str | Path = "results") -> Path:
    data = build_showcase_data(results_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / DATA_FILE
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    path.write_text(f"window.SHOWCASE_DATA = {payload};\n", encoding="utf-8")
    return path


class _NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - keep the console quiet during the talk
        pass


def serve(directory: str | Path = "showcase", port: int = 8000, open_browser: bool = True) -> None:
    handler = partial(_NoCacheHandler, directory=str(directory))
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://localhost:{port}/"
        print(f"serving {directory} at {url}  (Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)
        with contextlib.suppress(KeyboardInterrupt):
            httpd.serve_forever()
