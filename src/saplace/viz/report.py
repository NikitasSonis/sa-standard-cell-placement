"""Generate all figures and LaTeX/CSV tables for one result directory."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import mannwhitneyu

from ..netlist import Netlist
from ..runner import RunOutput
from ..telemetry import transition_by_acceptance
from .comparison import plot_density, plot_pareto, plot_quality_runtime
from .convergence import (
    plot_acceptance_profile,
    plot_convergence,
    plot_wasted_exploration,
    wasted_exploration_table,
)
from .load import ExperimentResults, load_results
from .placement_grid import plot_before_after
from .robustness import generalization_table, plot_generalization, plot_reference_gap, reference_table
from .scaling import plot_scaling, scaling_fits, scaling_table
from .style import apply_style, fig_size, save_figure


def summary_table(results: ExperimentResults) -> pd.DataFrame:
    """Mean/std/best/worst per variant, with Mann-Whitney U p-value vs. the best variant."""
    rows = []
    for vid in results.variant_ids:
        r = results.variant_runs(vid)
        rows.append(
            {
                "variant_id": vid,
                "label": results.labels[vid],
                "runs": len(r),
                "initial_hpwl_mean": r["initial_hpwl"].mean(),
                "final_hpwl_mean": r["final_hpwl"].mean(),
                "final_hpwl_std": r["final_hpwl"].std(),
                "final_hpwl_best": r["final_hpwl"].min(),
                "final_hpwl_worst": r["final_hpwl"].max(),
                "improvement_pct_mean": r["improvement_pct"].mean(),
                "time_mean": r["execution_time_sec"].mean(),
                "time_std": r["execution_time_sec"].std(),
                "iterations_mean": r["total_iterations"].mean(),
                "steps_mean": r["temperature_steps"].mean(),
            }
        )
    df = pd.DataFrame(rows)
    best = df.loc[df["final_hpwl_mean"].idxmin(), "variant_id"]
    ref = results.variant_runs(best)["final_hpwl"]
    pvals = []
    for vid in df["variant_id"]:
        other = results.variant_runs(vid)["final_hpwl"]
        if vid == best or len(ref) < 2 or len(other) < 2:
            pvals.append(math.nan)
        else:
            pvals.append(float(mannwhitneyu(ref, other, alternative="two-sided").pvalue))
    df["p_vs_best"] = pvals
    df["is_best"] = df["variant_id"] == best
    return df


def transition_table(results: ExperimentResults) -> pd.DataFrame:
    rows = []
    for vid in results.variant_ids:
        if results.is_quench(vid):
            continue
        r = results.variant_runs(vid)
        row = {"variant_id": vid, "label": results.labels[vid], "T0_median": r["T0"].median()}
        for col in ("T_transition_accept", "T_transition_heat"):
            s = r[col].dropna()
            row[f"{col}_median"] = s.median() if len(s) else math.nan
            row[f"{col}_q25"] = s.quantile(0.25) if len(s) else math.nan
            row[f"{col}_q75"] = s.quantile(0.75) if len(s) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


SENSITIVITY_THRESHOLDS = (0.05, 0.1, 0.2)


def transition_sensitivity_table(
    results: ExperimentResults, thresholds: tuple[float, ...] = SENSITIVITY_THRESHOLDS
) -> pd.DataFrame:
    """Acceptance-based transition temperature recomputed from the history for several thresholds.

    `progress_*` is the share of the run's moves done before the transition step.
    """
    rows = []
    for vid in results.variant_ids:
        if results.is_quench(vid):
            continue
        per_run = {th: ([], []) for th in thresholds}
        for _, h in results.variant_history(vid).groupby("run_id", sort=False):
            temps = h["T"].tolist()
            rates = h["uphill_accept_rate"].astype(float).tolist()
            iters = h["iteration"].tolist()
            for th in thresholds:
                T = transition_by_acceptance(temps, rates, th)
                if T is None:
                    continue
                i = temps.index(T)
                done_before = iters[i - 1] if i > 0 else 0
                per_run[th][0].append(T)
                per_run[th][1].append(done_before / iters[-1])
        for th in thresholds:
            ts, prog = pd.Series(per_run[th][0], dtype=float), pd.Series(per_run[th][1], dtype=float)
            rows.append({
                "variant_id": vid,
                "label": results.labels[vid],
                "threshold": th,
                "runs_with_transition": len(ts),
                "T_median": ts.median(),
                "T_q25": ts.quantile(0.25),
                "T_q75": ts.quantile(0.75),
                "progress_median": prog.median(),
            })
    return pd.DataFrame(rows)


def _latex_escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def latex_table(header: list[str], body: list[list[str]], caption: str, label: str) -> str:
    cols = "l" + "r" * (len(header) - 1)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
        *(" & ".join(row) + r" \\" for row in body),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _fmt(x: float, digits: int = 1) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{digits}f}"


def _fmt_p(p: float) -> str:
    if math.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def summary_latex(df: pd.DataFrame, name: str) -> str:
    header = ["Variant", "Init.", "Final (mean $\\pm$ std)", "Best", "Worst",
              "Impr. [\\%]", "Time [s]", "$p$"]
    body = []
    for _, r in df.iterrows():
        # Labels are authored as LaTeX/mathtext in the config, so they are used verbatim.
        label = r["label"]
        if r["is_best"]:
            label = rf"\textbf{{{label}}}"
        body.append([
            label,
            _fmt(r["initial_hpwl_mean"], 0),
            f"{_fmt(r['final_hpwl_mean'])} $\\pm$ {_fmt(r['final_hpwl_std'])}",
            _fmt(r["final_hpwl_best"], 0),
            _fmt(r["final_hpwl_worst"], 0),
            _fmt(r["improvement_pct_mean"]),
            f"{_fmt(r['time_mean'], 2)} $\\pm$ {_fmt(r['time_std'], 2)}",
            _fmt_p(r["p_vs_best"]),
        ])
    caption = (f"Results of {_latex_escape(name)} ({int(df['runs'].max())} runs per variant). "
               "$p$: two-sided Mann-Whitney U test of final HPWL against the best variant (bold).")
    return latex_table(header, body, caption, f"tab:{name}_summary")


def transition_latex(df: pd.DataFrame, name: str, threshold: float) -> str:
    header = ["Variant", "$T_0$", "$T^*_{\\mathrm{acc}}$ (median [IQR])", "$T^*_{C}$ (median [IQR])"]
    body = []
    for _, r in df.iterrows():
        body.append([
            r["label"],
            _fmt(r["T0_median"], 2),
            f"{_fmt(r['T_transition_accept_median'], 2)} [{_fmt(r['T_transition_accept_q25'], 2)}, "
            f"{_fmt(r['T_transition_accept_q75'], 2)}]",
            f"{_fmt(r['T_transition_heat_median'], 2)} [{_fmt(r['T_transition_heat_q25'], 2)}, "
            f"{_fmt(r['T_transition_heat_q75'], 2)}]",
        ])
    caption = (f"Exploration/exploitation transition temperatures in {_latex_escape(name)}. "
               f"$T^*_{{\\mathrm{{acc}}}}$: uphill acceptance first below {threshold:g}; "
               "$T^*_C$: peak of the specific heat $C(T)$.")
    return latex_table(header, body, caption, f"tab:{name}_transition")


def transition_sensitivity_latex(df: pd.DataFrame, name: str) -> str:
    thresholds = sorted(df["threshold"].unique())
    header = ["Variant", *(f"{100 * th:g}\\,\\%" for th in thresholds)]
    body = []
    for _, g in df.groupby("variant_id", sort=False):
        cells = [g["label"].iloc[0]]
        for th in thresholds:
            r = g[g["threshold"] == th].iloc[0]
            cells.append(f"{_fmt(r['T_median'], 2)} ({_fmt(100 * r['progress_median'], 0)}\\,\\%)")
        body.append(cells)
    # IQRs are kept in the CSV; including them here makes the table wider than a single LNCS column.
    caption = (f"Sensitivity of the acceptance-based transition temperature $T^*_{{\\mathrm{{acc}}}}$ to the "
               f"uphill-acceptance threshold (columns) in {_latex_escape(name)}: median over runs; in "
               "parentheses the median share of the run's moves performed before the transition.")
    return latex_table(header, body, caption, f"tab:{name}_transition_sensitivity")


def generalization_latex(df: pd.DataFrame, test: dict, name: str) -> str:
    header = ["Variant", "Mean rel. HPWL", "Worst rel. HPWL", "Mean rank", "\\#best"]
    body = [
        [r["label"], _fmt(r["mean_normalized_hpwl"], 3), _fmt(r["worst_normalized_hpwl"], 3),
         _fmt(r["mean_rank"], 2), str(int(r["times_best"]))]
        for _, r in df.iterrows()
    ]
    caption = (f"Robustness of the variant ranking over {test['circuits']} circuits in {_latex_escape(name)}. "
               "Rel. HPWL: mean final HPWL divided by the best variant on the same circuit. "
               f"Friedman test: $\\chi^2$={_fmt(test['statistic'], 2)}, $p$={_fmt_p(test['p_value'])}.")
    return latex_table(header, body, caption, f"tab:{name}_generalization")


def reference_latex(df: pd.DataFrame, name: str) -> str:
    header = ["Variant", "$N$", "Ratio (median [IQR])", "Best", "Beats ref. [\\%]"]
    body = [
        [r["label"], str(r["num_cells"]),
         f"{_fmt(r['ratio_median'], 3)} [{_fmt(r['ratio_q25'], 3)}, {_fmt(r['ratio_q75'], 3)}]",
         _fmt(r["ratio_best"], 3), _fmt(100 * r["share_beating_reference"], 0)]
        for _, r in df.iterrows()
    ]
    caption = (f"Final HPWL relative to the planted reference layout in {_latex_escape(name)} "
               "(ratio $<$ 1: annealing found a better placement than the reference).")
    return latex_table(header, body, caption, f"tab:{name}_reference")


def _placement_figures(results: ExperimentResults, out_dir: Path) -> list[Path]:
    paths = []
    for vid in results.variant_ids:
        run_id = results.median_run(vid)
        p = results.placement(vid, run_id)
        if p is None:
            continue
        nl = results.netlist(p["netlist_hash"])
        fig = plot_before_after(nl, p["rows"], p["cols"], p["initial_slots"], p["final_slots"],
                                p["initial_hpwl"], p["final_hpwl"])
        paths += save_figure(fig, out_dir, f"placement_{vid}")
    return paths


def generate_report(
    target: str | Path,
    *,
    results_root: str | Path = "results",
    out_root: str | Path = "figures",
    template: str = "lncs",
    log: Callable[[str], None] = print,
) -> list[Path]:
    results = load_results(target, results_root)
    apply_style(template)
    out_dir = Path(out_root) / results.name
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = results.config.analysis
    written: list[Path] = []

    summary = summary_table(results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.tex").write_text(summary_latex(summary, results.name), encoding="utf-8")
    written += [out_dir / "summary.csv", out_dir / "summary.tex"]

    transitions = transition_table(results)
    if not transitions.empty:
        transitions.to_csv(out_dir / "transitions.csv", index=False)
        (out_dir / "transitions.tex").write_text(
            transition_latex(transitions, results.name, analysis.transition_threshold), encoding="utf-8"
        )
        written += [out_dir / "transitions.csv", out_dir / "transitions.tex"]

    if "acceptance" in analysis.plots and not results.history.empty:
        sens = transition_sensitivity_table(results)
        if not sens.empty:
            sens.to_csv(out_dir / "transition_sensitivity.csv", index=False)
            (out_dir / "transition_sensitivity.tex").write_text(
                transition_sensitivity_latex(sens, results.name), encoding="utf-8")
            written += [out_dir / "transition_sensitivity.csv", out_dir / "transition_sensitivity.tex"]

    plotters: dict[str, Callable[[], list[Path]]] = {
        "convergence": lambda: save_figure(plot_convergence(results, "iteration"), out_dir, "convergence_iteration"),
        "convergence_T": lambda: save_figure(plot_convergence(results, "T"), out_dir, "convergence_temperature"),
        "acceptance": lambda: save_figure(
            plot_acceptance_profile(results, analysis.transition_threshold), out_dir, "acceptance_profile"),
        "wasted_exploration": lambda: save_figure(
            plot_wasted_exploration(results, analysis.exploration_progress), out_dir, "wasted_exploration"),
        "quality_runtime": lambda: save_figure(plot_quality_runtime(results), out_dir, "quality_runtime"),
        "pareto": lambda: save_figure(plot_pareto(results), out_dir, "pareto"),
        "density": lambda: save_figure(plot_density(results), out_dir, "density"),
        "scaling": lambda: save_figure(plot_scaling(results), out_dir, "scaling"),
        "placement": lambda: _placement_figures(results, out_dir),
        "generalization": lambda: save_figure(plot_generalization(results), out_dir, "generalization"),
        "reference_gap": lambda: save_figure(plot_reference_gap(results), out_dir, "reference_gap"),
    }
    for name in analysis.plots:
        written += plotters[name]()

    if "wasted_exploration" in analysis.plots:
        wasted_exploration_table(results, analysis.exploration_progress).to_csv(
            out_dir / "wasted_exploration.csv", index=False)
        written.append(out_dir / "wasted_exploration.csv")
    if "scaling" in analysis.plots:
        scaling_table(results).to_csv(out_dir / "scaling.csv", index=False)
        scaling_fits(results).to_csv(out_dir / "scaling_fit.csv", index=False)
        written += [out_dir / "scaling.csv", out_dir / "scaling_fit.csv"]
    if "generalization" in analysis.plots:
        table, test = generalization_table(results)
        table.to_csv(out_dir / "generalization.csv", index=False)
        (out_dir / "generalization.tex").write_text(
            generalization_latex(table, test, results.name), encoding="utf-8")
        written += [out_dir / "generalization.csv", out_dir / "generalization.tex"]
    if "reference_gap" in analysis.plots:
        table = reference_table(results)
        table.to_csv(out_dir / "reference_gap.csv", index=False)
        (out_dir / "reference_gap.tex").write_text(reference_latex(table, results.name), encoding="utf-8")
        written += [out_dir / "reference_gap.csv", out_dir / "reference_gap.tex"]

    log(f"{results.name}: wrote {len(written)} files to {out_dir}")
    return written


def single_run_figures(output: RunOutput, netlist: Netlist, out_dir: Path, template: str = "lncs") -> list[Path]:
    """Before/after grid and convergence trace for one run (used by `saplace run --plot`)."""
    apply_style(template)
    p, s = output.placement, output.summary
    name = f"{s['variant_id']}_run{s['run_id']:03d}"
    paths = save_figure(
        plot_before_after(netlist, p["rows"], p["cols"], p["initial_slots"], p["final_slots"],
                          p["initial_hpwl"], p["final_hpwl"]),
        out_dir, f"placement_{name}",
    )
    h = pd.DataFrame(output.history)
    fig, ax = plt.subplots(figsize=fig_size("single", 0.7))
    ax.plot(h["iteration"], h["cost"], label="current")
    ax.plot(h["iteration"], h["best_cost"], "--", label="best")
    ax.set_xscale("log")
    ax.set_xlabel("Iteration (log)")
    ax.set_ylabel("HPWL")
    if (h["T"] > 0).any():
        ax_t = ax.twinx()
        ax_t.plot(h["iteration"], h["T"], color="grey", linewidth=0.8)
        ax_t.set_yscale("log")
        ax_t.set_ylabel("Temperature $T$", color="grey")
        ax_t.grid(False)
    ax.legend(loc="upper right")
    paths += save_figure(fig, out_dir, f"convergence_{name}")
    return paths
