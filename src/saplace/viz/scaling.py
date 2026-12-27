"""Scalability figure (RQ1)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import ticker

from .load import ExperimentResults
from .style import OKABE_ITO, fig_size, plain_log_axis


def fit_power_law(n: np.ndarray, t: np.ndarray) -> dict:
    """Least-squares fit of log t = b log n + log a. Returns exponent b, prefactor a, R^2."""
    ln, lt = np.log(n), np.log(t)
    b, log_a = np.polyfit(ln, lt, 1)
    pred = b * ln + log_a
    ss_res = float(np.sum((lt - pred) ** 2))
    ss_tot = float(np.sum((lt - lt.mean()) ** 2))
    return {"exponent": float(b), "prefactor": float(np.exp(log_a)),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")}


def scaling_table(results: ExperimentResults) -> pd.DataFrame:
    g = results.runs.groupby("num_cells")
    return pd.DataFrame(
        {
            "runs": g.size(),
            "time_mean": g["execution_time_sec"].mean(),
            "time_std": g["execution_time_sec"].std(),
            "iterations_mean": g["total_iterations"].mean(),
            "us_per_move_mean": g["us_per_move"].mean(),
            "us_per_move_std": g["us_per_move"].std(),
            "improvement_pct_mean": g["improvement_pct"].mean(),
        }
    ).reset_index()


def scaling_fits(results: ExperimentResults) -> pd.DataFrame:
    r = results.runs
    rows = []
    for metric in ("execution_time_sec", "total_iterations", "us_per_move"):
        fit = fit_power_law(r["num_cells"].to_numpy(float), r[metric].to_numpy(float))
        rows.append({"metric": metric, **fit})
    return pd.DataFrame(rows)


def plot_scaling(results: ExperimentResults) -> plt.Figure:
    """(a) Runtime vs. N (log-log, power-law fit). (b) Decomposition: moves x cost per move."""
    r = results.runs
    table = scaling_table(results)
    fit = fit_power_law(r["num_cells"].to_numpy(float), r["execution_time_sec"].to_numpy(float))
    fig, (ax_t, ax_d) = plt.subplots(1, 2, figsize=fig_size("double", 0.36))

    ax_t.scatter(r["num_cells"], r["execution_time_sec"], s=5, color=OKABE_ITO[0], alpha=0.35, linewidths=0)
    ax_t.errorbar(table["num_cells"], table["time_mean"], yerr=table["time_std"],
                  fmt="o", color=OKABE_ITO[0], markersize=4, capsize=2, label="mean $\\pm$ std")
    n_line = np.geomspace(table["num_cells"].min(), table["num_cells"].max(), 100)
    ax_t.plot(n_line, fit["prefactor"] * n_line ** fit["exponent"], "--", color=OKABE_ITO[3],
              label=f"$t \\propto N^{{{fit['exponent']:.2f}}}$ ($R^2$={fit['r2']:.3f})")
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    for axis in (ax_t.xaxis, ax_t.yaxis):
        plain_log_axis(axis)
    ax_t.set_xticks(table["num_cells"], [str(n) for n in table["num_cells"]])
    ax_t.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_t.set_xlabel("Number of cells $N$")
    ax_t.set_ylabel("Execution time [s]")
    ax_t.set_title("(a) Runtime scaling")
    ax_t.legend(loc="upper left")

    ax_d.plot(table["num_cells"], table["iterations_mean"], "o-", color=OKABE_ITO[2], label="moves per run")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    for axis in (ax_d.xaxis, ax_d.yaxis):
        plain_log_axis(axis)
    ax_d.set_xticks(table["num_cells"], [str(n) for n in table["num_cells"]])
    ax_d.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_d.set_xlabel("Number of cells $N$")
    ax_d.set_ylabel("Moves per run", color=OKABE_ITO[2])
    ax_r = ax_d.twinx()
    ax_r.errorbar(table["num_cells"], table["us_per_move_mean"], yerr=table["us_per_move_std"],
                  fmt="s-", color=OKABE_ITO[1], markersize=3, capsize=2, label="$\\mu$s per move")
    ax_r.set_ylabel("Time per move [$\\mu$s]", color=OKABE_ITO[1])
    ax_r.set_ylim(bottom=0)
    ax_r.grid(False)
    ax_r.spines["right"].set_visible(True)
    ax_d.set_title("(b) Moves $\\times$ cost per move")
    return fig
