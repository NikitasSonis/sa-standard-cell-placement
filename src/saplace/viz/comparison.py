"""Distribution comparisons across variants (RQ2, RQ3)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from .load import ExperimentResults
from .style import fig_size, plain_log_axis, variant_colors


def box_with_points(ax: plt.Axes, results: ExperimentResults, metric: str, ylabel: str) -> None:
    ids = results.variant_ids
    colors = variant_colors(ids)
    data = [results.variant_runs(v)[metric].dropna().to_numpy() for v in ids]
    positions = np.arange(1, len(ids) + 1)
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.0},
    )
    for patch, vid in zip(bp["boxes"], ids, strict=True):
        patch.set_facecolor(colors[vid])
        patch.set_alpha(0.35)
    jitter = np.random.default_rng(0)
    for pos, d, vid in zip(positions, data, ids, strict=True):
        ax.scatter(
            pos + jitter.uniform(-0.15, 0.15, len(d)), d,
            s=5, color=colors[vid], linewidths=0, zorder=3,
        )
    ax.set_xticks(positions, [results.labels[v] for v in ids], rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    finite = np.concatenate([d for d in data if len(d)]) if any(len(d) for d in data) else np.array([])
    if finite.size and finite.min() > 0 and finite.max() / finite.min() > 20:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def plot_quality_runtime(results: ExperimentResults) -> plt.Figure:
    """Final HPWL and runtime side by side - the quality/runtime trade-off."""
    fig, (ax_q, ax_t) = plt.subplots(1, 2, figsize=fig_size("double", 0.36))
    box_with_points(ax_q, results, "final_hpwl", "Final HPWL")
    box_with_points(ax_t, results, "execution_time_sec", "Execution time [s]")
    ax_q.set_title("(a) Placement quality")
    ax_t.set_title("(b) Runtime")
    return fig


def plot_pareto(results: ExperimentResults) -> plt.Figure:
    """Mean runtime vs. mean final HPWL (+/- 1 std) per variant."""
    fig, ax = plt.subplots(figsize=fig_size("single", 0.75))
    colors = variant_colors(results.variant_ids)
    for vid in results.variant_ids:
        r = results.variant_runs(vid)
        t, q = r["execution_time_sec"], r["final_hpwl"]
        ax.errorbar(
            t.mean(), q.mean(), xerr=t.std(), yerr=q.std(),
            fmt="o", color=colors[vid], markersize=4, capsize=2, linewidth=0.8,
            label=results.labels[vid],
        )
    ax.set_xscale("log")
    plain_log_axis(ax.xaxis)
    ax.set_xlabel("Mean execution time [s] (log)")
    ax.set_ylabel("Mean final HPWL")
    ax.legend(loc="best")
    return fig


def plot_density(results: ExperimentResults) -> plt.Figure:
    """Sparse vs. dense: relative improvement, HPWL per net, runtime."""
    fig, axes = plt.subplots(1, 3, figsize=fig_size("double", 0.34))
    box_with_points(axes[0], results, "improvement_pct", "HPWL reduction [%]")
    box_with_points(axes[1], results, "final_hpwl_per_net", "Final HPWL per net")
    box_with_points(axes[2], results, "execution_time_sec", "Execution time [s]")
    for ax, title in zip(axes, ("(a) Improvement", "(b) Normalized quality", "(c) Runtime"), strict=True):
        ax.set_title(title)
    return fig
