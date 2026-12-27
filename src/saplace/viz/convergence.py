"""Convergence and exploration/exploitation figures (RQ3, RQ4)."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..telemetry import MIN_ACTIVE_UPHILL_RATE
from .load import ExperimentResults
from .style import fig_size, variant_colors


def median_band(
    hist: pd.DataFrame, value: str, x: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-step x and the 25/50/75 % quantiles of `value` across runs.

    Runs that stopped early are forward-filled with their final value (the placement no longer
    changes), so the band always covers all runs.
    """
    piv = hist.pivot(index="step", columns="run_id", values=value).sort_index().ffill()
    xs = hist.groupby("step")[x].median().sort_index()
    q = piv.quantile([0.25, 0.5, 0.75], axis=1).T
    return xs.to_numpy(), q[0.25].to_numpy(), q[0.5].to_numpy(), q[0.75].to_numpy()


def plot_convergence(results: ExperimentResults, x: str = "iteration") -> plt.Figure:
    """Median HPWL (with IQR band) vs. iteration or temperature, one line per variant."""
    fig, ax = plt.subplots(figsize=fig_size("single", 0.7))
    colors = variant_colors(results.variant_ids)
    for vid in results.variant_ids:
        if x == "T" and results.is_quench(vid):
            continue
        h = results.variant_history(vid)
        if h.empty:
            continue
        xs, lo, med, hi = median_band(h, "cost", x)
        ax.plot(xs, med, color=colors[vid], label=results.labels[vid])
        ax.fill_between(xs, lo, hi, color=colors[vid], alpha=0.2, linewidth=0)
    ax.set_xscale("log")
    if x == "T":
        ax.invert_xaxis()
        ax.set_xlabel("Temperature $T$ (log, decreasing)")
    else:
        ax.set_xlabel("Iteration (moves attempted, log)")
    ax.set_ylabel("HPWL")
    ax.legend(loc="best")
    return fig


def plot_acceptance_profile(results: ExperimentResults, threshold: float) -> plt.Figure:
    """Top: uphill acceptance rate vs. T. Bottom: specific heat C(T) = Var(cost)/T^2."""
    fig, (ax_a, ax_c) = plt.subplots(2, 1, sharex=True, figsize=fig_size("single", 1.15))
    colors = variant_colors(results.variant_ids)
    for vid in results.variant_ids:
        if results.is_quench(vid):
            continue
        h = results.variant_history(vid)
        h = h[h["T"] > 0]
        if h.empty:
            continue
        c = colors[vid]
        xs, lo, med, hi = median_band(h, "uphill_accept_rate", "T")
        ax_a.plot(xs, med, color=c, label=results.labels[vid])
        ax_a.fill_between(xs, lo, hi, color=c, alpha=0.15, linewidth=0)

        _, _, heat, _ = median_band(h, "specific_heat", "T")
        active = med >= MIN_ACTIVE_UPHILL_RATE
        ax_c.plot(xs[active], heat[active], color=c)

        runs = results.variant_runs(vid)
        t_acc = runs["T_transition_accept"].median()
        t_heat = runs["T_transition_heat"].median()
        if not math.isnan(t_acc):
            ax_a.axvline(t_acc, color=c, linestyle=":", linewidth=0.9)
        if not math.isnan(t_heat):
            ax_c.axvline(t_heat, color=c, linestyle=":", linewidth=0.9)

    ax_a.axhline(threshold, color="grey", linestyle="--", linewidth=0.8)
    ax_a.set_ylabel("Uphill acceptance rate")
    ax_a.set_ylim(0, 1.02)
    ax_a.legend(loc="upper right")
    ax_c.set_yscale("log")
    ax_c.set_ylabel(r"$C(T)=\mathrm{Var}(\mathrm{HPWL})/T^2$")
    ax_c.set_xscale("log")
    ax_c.invert_xaxis()
    ax_c.set_xlabel("Temperature $T$ (log, decreasing)")
    return fig


def exploration_onset(hist_run: pd.DataFrame, initial: float, final: float, progress: float) -> dict:
    """First step at which the run achieved `progress` of its total HPWL reduction.

    Iterations before that point are counted as wasted exploration (cost still at the level
    of a random placement).
    """
    hist_run = hist_run.sort_values("step")
    total_iter = float(hist_run["iteration"].iloc[-1])
    if initial <= final:
        return {"onset_iteration": math.nan, "onset_T": math.nan, "total_iterations": total_iter}
    level = initial - progress * (initial - final)
    hit = hist_run[hist_run["cost_mean"] <= level]
    if hit.empty:
        return {"onset_iteration": total_iter, "onset_T": math.nan, "total_iterations": total_iter}
    row = hit.iloc[0]
    # Iterations completed before the onset step started.
    onset = float(row["iteration"] - row["moves"])
    return {"onset_iteration": onset, "onset_T": float(row["T"]), "total_iterations": total_iter}


def wasted_exploration_table(results: ExperimentResults, progress: float) -> pd.DataFrame:
    rows = []
    for vid in results.variant_ids:
        h = results.variant_history(vid)
        per_run = []
        for _, r in results.variant_runs(vid).iterrows():
            o = exploration_onset(h[h["run_id"] == r["run_id"]], r["initial_hpwl"], r["final_hpwl"], progress)
            o["fraction"] = o["onset_iteration"] / o["total_iterations"]
            per_run.append(o)
        df = pd.DataFrame(per_run)
        rows.append(
            {
                "variant_id": vid,
                "label": results.labels[vid],
                "median_onset_iteration": df["onset_iteration"].median(),
                "median_total_iterations": df["total_iterations"].median(),
                "median_wasted_fraction": df["fraction"].median(),
                "median_onset_T": df["onset_T"].median(),
            }
        )
    return pd.DataFrame(rows)


def plot_wasted_exploration(results: ExperimentResults, progress: float) -> plt.Figure:
    """Median HPWL vs. iteration with the wasted-exploration prefix shaded per variant."""
    table = wasted_exploration_table(results, progress).set_index("variant_id")
    fig, ax = plt.subplots(figsize=fig_size("single", 0.7))
    colors = variant_colors(results.variant_ids)
    for vid in results.variant_ids:
        h = results.variant_history(vid)
        if h.empty:
            continue
        xs, lo, med, hi = median_band(h, "cost", "iteration")
        frac = table.loc[vid, "median_wasted_fraction"]
        label = results.labels[vid]
        if not math.isnan(frac):
            label += f" ({100 * frac:.0f}% wasted)"
        ax.plot(xs, med, color=colors[vid], label=label)
        ax.fill_between(xs, lo, hi, color=colors[vid], alpha=0.15, linewidth=0)
        onset = table.loc[vid, "median_onset_iteration"]
        if not math.isnan(onset) and onset > 0:
            ax.axvspan(0, onset, color=colors[vid], alpha=0.08, linewidth=0)
            ax.axvline(onset, color=colors[vid], linestyle=":", linewidth=0.9)
    ax.set_xlabel("Iteration (moves attempted)")
    ax.set_ylabel("HPWL")
    ax.set_xlim(left=0)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.4 * (hi - lo))  # headroom so the legend does not cover the curves
    ax.legend(loc="upper right")
    return fig
