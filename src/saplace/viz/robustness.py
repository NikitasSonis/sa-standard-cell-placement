"""Robustness across circuits and distance to a planted reference layout."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

from .comparison import box_with_points
from .load import ExperimentResults
from .style import fig_size, variant_colors


def circuit_means(results: ExperimentResults) -> pd.DataFrame:
    """Mean final HPWL per circuit (rows) and variant (columns)."""
    piv = results.runs.pivot_table(index="circuit_index", columns="variant_id", values="final_hpwl", aggfunc="mean")
    return piv[results.variant_ids]


def generalization_table(results: ExperimentResults) -> tuple[pd.DataFrame, dict]:
    """Per variant: HPWL relative to the best variant on each circuit and rank statistics.

    The Friedman test treats circuits as blocks: does the ranking of variants differ
    systematically, consistently across circuits?
    """
    means = circuit_means(results)
    normalized = means.div(means.min(axis=1), axis=0)
    ranks = means.rank(axis=1, method="average")
    table = pd.DataFrame(
        {
            "variant_id": means.columns,
            "label": [results.labels[v] for v in means.columns],
            "mean_normalized_hpwl": normalized.mean().to_numpy(),
            "worst_normalized_hpwl": normalized.max().to_numpy(),
            "mean_rank": ranks.mean().to_numpy(),
            "times_best": (ranks == 1).sum().to_numpy(),
            "circuits": len(means),
        }
    )
    test = {"statistic": math.nan, "p_value": math.nan, "circuits": len(means), "variants": means.shape[1]}
    if means.shape[0] >= 2 and means.shape[1] >= 3:
        stat, p = friedmanchisquare(*[means[c].to_numpy() for c in means.columns])
        test.update(statistic=float(stat), p_value=float(p))
    return table, test


def plot_generalization(results: ExperimentResults) -> plt.Figure:
    """(a) Mean HPWL relative to the best variant, per circuit. (b) Mean rank across circuits."""
    means = circuit_means(results)
    normalized = means.div(means.min(axis=1), axis=0)
    table, test = generalization_table(results)
    colors = variant_colors(results.variant_ids)
    fig, (ax_n, ax_r) = plt.subplots(1, 2, figsize=fig_size("double", 0.36), width_ratios=(1.6, 1))

    x = np.arange(1, len(normalized) + 1)
    for vid in normalized.columns:
        ax_n.plot(x, normalized[vid], "o-", color=colors[vid], markersize=3, label=results.labels[vid])
    ax_n.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax_n.set_xticks(x, [f"C{i}" for i in x])
    ax_n.set_xlabel("Circuit")
    ax_n.set_ylabel("Mean final HPWL / best variant")
    ax_n.set_title("(a) Relative quality per circuit")
    # Colours match the bars in (b), which carry the labels; a legend here would cover the lines.

    pos = np.arange(len(table))
    ax_r.bar(pos, table["mean_rank"], color=[colors[v] for v in table["variant_id"]], alpha=0.8)
    ax_r.set_xticks(pos, table["label"], rotation=30, ha="right")
    ax_r.set_ylabel("Mean rank (1 = best)")
    p = test["p_value"]
    ax_r.set_title("(b) Rank across circuits" + ("" if math.isnan(p) else f", Friedman $p$={p:.2g}"))
    return fig


def reference_table(results: ExperimentResults) -> pd.DataFrame:
    rows = []
    for vid in results.variant_ids:
        r = results.variant_runs(vid)["reference_ratio"].dropna()
        if r.empty:
            continue
        rows.append(
            {
                "variant_id": vid,
                "label": results.labels[vid],
                "num_cells": int(results.variant_runs(vid)["num_cells"].iloc[0]),
                "ratio_median": r.median(),
                "ratio_q25": r.quantile(0.25),
                "ratio_q75": r.quantile(0.75),
                "ratio_best": r.min(),
                "share_beating_reference": float((r < 1.0).mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_reference_gap(results: ExperimentResults) -> plt.Figure:
    """Final HPWL relative to the planted reference layout (1.0 = as good as the reference)."""
    fig, ax = plt.subplots(figsize=fig_size("single", 0.7))
    box_with_points(ax, results, "reference_ratio", "Final HPWL / planted reference")
    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    return fig
