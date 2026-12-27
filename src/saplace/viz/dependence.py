"""Does the best cooling rate depend on size and density? Paired slow-vs-fast comparison (RQ3)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .load import ExperimentResults
from .style import OKABE_ITO, fig_size


def paired_gain(slow: pd.DataFrame, fast: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per variant: relative HPWL reduction of the slow over the fast schedule, paired by run.

    Both result sets must come from configs with the same base seed and circuits, so run r of a
    variant starts from the same initial placement in both.
    """
    cols = ["variant_id", "run_id", key, "final_hpwl", "execution_time_sec"]
    m = slow[cols].merge(fast[cols], on=["variant_id", "run_id", key], suffixes=("_slow", "_fast"))
    m["gain_pct"] = 100 * (m["final_hpwl_fast"] - m["final_hpwl_slow"]) / m["final_hpwl_fast"]
    rows = []
    for vid, g in m.groupby("variant_id", sort=False):
        diff = g["final_hpwl_fast"] - g["final_hpwl_slow"]
        p = float(wilcoxon(diff).pvalue) if len(g) >= 2 and diff.any() else float("nan")
        rows.append({
            "variant_id": vid,
            key: g[key].iloc[0],
            "runs": len(g),
            "gain_pct_mean": g["gain_pct"].mean(),
            "gain_pct_std": g["gain_pct"].std(),
            "slow_wins": int((diff > 0).sum()),
            "wilcoxon_p": p,
            "time_factor": g["execution_time_sec_slow"].mean() / g["execution_time_sec_fast"].mean(),
        })
    return pd.DataFrame(rows).sort_values(key).reset_index(drop=True)


def _ratio_by_size(results: ExperimentResults) -> pd.DataFrame:
    g = results.runs.groupby("num_cells")["reference_ratio"]
    return pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75)}).reset_index()


def plot_schedule_dependence(
    scaling: tuple[ExperimentResults, ExperimentResults],
    density: tuple[ExperimentResults, ExperimentResults],
    reference: tuple[ExperimentResults, ExperimentResults],
    labels: tuple[str, str] = (r"$\alpha$=0.99", r"$\alpha$=0.90"),
) -> plt.Figure:
    """(a) gain vs. N, (b) gain vs. nets per cell, (c) reference ratio vs. N for both schedules.

    Each pair is (slow, fast).
    """
    fig, axes = plt.subplots(1, 3, figsize=fig_size("double", 0.42))
    gain_n = paired_gain(scaling[0].runs, scaling[1].runs, "num_cells")
    gain_ref = paired_gain(reference[0].runs, reference[1].runs, "num_cells")
    ax = axes[0]
    for df, label, c, m in ((gain_n, "random", OKABE_ITO[0], "o"),
                            (gain_ref, "structured", OKABE_ITO[2], "s")):
        ax.errorbar(df["num_cells"], df["gain_pct_mean"], yerr=df["gain_pct_std"], fmt=f"{m}-", color=c,
                    markersize=3, capsize=2, label=label)
    ax.set_xscale("log")
    ax.set_xticks(gain_n["num_cells"], [str(n) for n in gain_n["num_cells"]])
    ax.minorticks_off()
    ax.set_xlabel("Number of cells $N$")
    ax.set_ylabel("HPWL reduction [%]")
    ax.set_ylim(0, 1.45 * (gain_ref["gain_pct_mean"] + gain_ref["gain_pct_std"]).max())
    ax.legend(loc="upper left")
    ax.set_title("(a) Size")

    dens = paired_gain(density[0].runs, density[1].runs, "num_nets")
    cells = density[0].runs.groupby("num_nets")["num_cells"].first()
    x = dens["num_nets"] / dens["num_nets"].map(cells)
    ax = axes[1]
    ax.errorbar(x, dens["gain_pct_mean"], yerr=dens["gain_pct_std"], fmt="o-", color=OKABE_ITO[0],
                markersize=3, capsize=2)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("Nets per cell ($N$=100)")
    ax.set_ylabel("HPWL reduction [%]")
    ax.set_ylim(bottom=0)
    ax.set_title("(b) Density")

    ax = axes[2]
    styles = ((reference[0], labels[0], OKABE_ITO[0], "o"), (reference[1], labels[1], OKABE_ITO[1], "s"))
    for res, label, c, m in styles:
        r = _ratio_by_size(res)
        ax.errorbar(r["num_cells"], r["median"], yerr=[r["median"] - r["q25"], r["q75"] - r["median"]],
                    fmt=f"{m}-", color=c, markersize=3, capsize=2, label=label)
    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xticks(gain_ref["num_cells"], [str(n) for n in gain_ref["num_cells"]])
    ax.minorticks_off()
    ax.set_xlabel("Number of cells $N$")
    ax.set_ylabel("Final HPWL / reference")
    ax.legend(loc="upper left")
    ax.set_title("(c) Distance to reference")
    return fig


def dependence_table(
    scaling: tuple[ExperimentResults, ExperimentResults],
    density: tuple[ExperimentResults, ExperimentResults],
    reference: tuple[ExperimentResults, ExperimentResults],
) -> pd.DataFrame:
    parts = []
    for name, (slow, fast), key in (("scaling", scaling, "num_cells"), ("density", density, "num_nets"),
                                    ("reference", reference, "num_cells")):
        df = paired_gain(slow.runs, fast.runs, key).rename(columns={key: "level"})
        df.insert(0, "experiment", name)
        df.insert(2, "factor", key)
        parts.append(df)
    return pd.concat(parts, ignore_index=True).replace({np.nan: None})
