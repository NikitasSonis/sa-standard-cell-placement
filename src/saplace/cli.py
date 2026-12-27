"""Command line interface: saplace {generate,info,run,experiment,plot,dependence,showcase}."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .generator import generate_netlist
from .placement import Grid
from .schedules import exponential_level_count


def _cmd_generate(args: argparse.Namespace) -> int:
    nl = generate_netlist(
        args.cells, args.nets,
        min_degree=args.min_degree, max_degree=args.max_degree,
        degree_p=args.degree_p, locality=args.locality, seed=args.seed,
    )
    nl.save(args.output)
    grid = Grid.for_cells(nl.num_cells, args.utilization)
    print(f"{nl.name}: {nl.num_cells} cells, {nl.num_nets} nets, {nl.num_pins} pins, "
          f"density {nl.density:.2f}, avg net degree {nl.avg_net_degree:.2f}, "
          f"grid {grid.rows}x{grid.cols} -> {args.output}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    from .runner import effective_jobs, planned_runs

    cfg = load_config(args.config)
    print(f"{cfg.name}: {cfg.description}")
    print(f"runs/variant={cfg.runs}  timing_mode={cfg.timing_mode}  "
          f"jobs={effective_jobs(cfg, None)}  plots={list(cfg.analysis.plots)}")
    if cfg.circuit_seeds:
        print(f"circuits: {cfg.num_circuits} (seeds {list(cfg.circuit_seeds)}) -> "
              f"{cfg.runs_per_variant} runs per variant; rows below show the first circuit")
    total_moves = 0
    for v, nl in planned_runs(cfg):
        grid = v.grid.build(nl.num_cells)
        mpt = v.anneal.moves_per_cell * nl.num_cells
        sch = v.schedule
        needs_T0 = sch.kind != "quench" or sch.match_alpha is not None
        moves = None
        if needs_T0 and v.anneal.auto_T0:
            plan = "depends on auto T0"
        elif sch.kind == "quench":
            moves = sch.max_moves or exponential_level_count(
                float(v.anneal.T0), v.anneal.T_min, sch.match_alpha) * mpt
            plan = f"budget {moves:,} moves"
        else:
            T0, T_min = float(v.anneal.T0), v.anneal.T_min
            if sch.kind == "linear" and sch.c is not None:
                levels = int((T0 - T_min) / sch.c) + 1
            else:
                levels = exponential_level_count(T0, T_min, sch.alpha or sch.match_alpha)
            moves = levels * mpt
            plan = f"<= {levels} levels, <= {moves:,} moves"
        if moves:
            total_moves += moves * cfg.runs_per_variant
        print(f"  {v.id:<14} cells={nl.num_cells:<5} nets={nl.num_nets:<5} density={nl.density:<5.2f} "
              f"grid={grid.rows}x{grid.cols:<4} T0={v.anneal.T0!s:<7} {sch.build().describe():<28} {plan}")
    if total_moves:
        print(f"upper bound on known move counts: {total_moves:,} moves "
              f"(~{total_moves * 6e-6 / 60:.0f} CPU-min at 6 us/move, measured 2026-11-18)")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .runner import execute_single

    cfg = load_config(args.config)
    output, netlist = execute_single(cfg, args.variant, args.run)
    s = output.summary
    for key in ("variant_id", "run_id", "seed", "schedule", "T0", "initial_hpwl", "final_hpwl",
                "best_hpwl", "improvement_pct", "execution_time_sec", "us_per_move",
                "total_iterations", "temperature_steps", "stop_reason",
                "T_transition_accept", "T_transition_heat"):
        print(f"{key:>20}: {s[key]}")
    if args.plot:
        from .viz.report import single_run_figures

        for p in single_run_figures(output, netlist, Path(args.plot), args.template):
            print(f"wrote {p}")
    return 0


def _cmd_experiment(args: argparse.Namespace) -> int:
    from .runner import run_experiment

    if args.resume:
        cfg = load_config(Path(args.resume) / "config.yaml")
    else:
        if not args.config:
            print("error: CONFIG is required unless --resume is given", file=sys.stderr)
            return 2
        cfg = load_config(args.config)
        if args.runs is not None:
            cfg = cfg.with_runs(args.runs)
    out = run_experiment(cfg, args.results, jobs=args.jobs, resume=args.resume)
    if args.plot:
        from .viz.report import generate_report

        generate_report(out, results_root=args.results, out_root=args.figures, template=args.template)
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from .viz.load import discover_experiments
    from .viz.report import generate_report

    targets = list(args.targets)
    if args.all:
        targets += [str(p) for p in discover_experiments(args.results)]
    if not targets:
        print("error: give result paths/experiment names or --all", file=sys.stderr)
        return 2
    for t in targets:
        generate_report(t, results_root=args.results, out_root=args.figures, template=args.template)
    return 0


def _cmd_dependence(args: argparse.Namespace) -> int:
    from .viz.dependence import dependence_table, plot_schedule_dependence
    from .viz.load import load_results
    from .viz.style import apply_style, save_figure

    apply_style(args.template)

    def pair(base: str):
        return (load_results(f"{base}_{args.slow}", args.results), load_results(f"{base}_{args.fast}", args.results))

    pairs = (pair("exp3_scaling"), pair("exp3_density"), pair("exp4_reference_gap"))
    out = Path(args.figures) / "schedule_dependence"
    written = save_figure(plot_schedule_dependence(*pairs), out, "schedule_dependence")
    dependence_table(*pairs).to_csv(out / "schedule_dependence.csv", index=False)
    print(f"wrote {len(written) + 1} files to {out}")
    return 0


def _cmd_showcase(args: argparse.Namespace) -> int:
    from .showcase import DATA_FILE, build_showcase_data, export_showcase, serve

    out = Path(args.out)
    if not args.no_export or not (out / DATA_FILE).exists():
        path = export_showcase(out, args.results)
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    if args.video:
        from .viz.race_video import render_race_video

        print("rendering schedule-race video (about 2-4 min) ...")
        path = render_race_video(build_showcase_data(args.results), out / "race.mp4")
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    if args.serve:
        serve(out, args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="saplace", description="Simulated annealing standard cell placement")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate a synthetic netlist JSON")
    g.add_argument("--cells", type=int, required=True)
    g.add_argument("--nets", type=int, required=True)
    g.add_argument("--min-degree", type=int, default=2)
    g.add_argument("--max-degree", type=int, default=5)
    g.add_argument("--degree-p", type=float, default=0.5)
    g.add_argument("--locality", type=float, default=0.0)
    g.add_argument("--utilization", type=float, default=0.8, help="only used for the printed grid size")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("-o", "--output", required=True)
    g.set_defaults(func=_cmd_generate)

    i = sub.add_parser("info", help="show the variants and planned effort of a config")
    i.add_argument("config")
    i.set_defaults(func=_cmd_info)

    r = sub.add_parser("run", help="execute a single run of one variant (no files unless --plot)")
    r.add_argument("config")
    r.add_argument("--variant", required=True)
    r.add_argument("--run", type=int, default=0)
    r.add_argument("--plot", metavar="DIR", help="write before/after and convergence figures to DIR")
    r.add_argument("--template", default="lncs")
    r.set_defaults(func=_cmd_run)

    e = sub.add_parser("experiment", help="run all variants x runs of a config")
    e.add_argument("config", nargs="?")
    e.add_argument("--jobs", type=int, help="worker processes (ignored when timing_mode=exclusive)")
    e.add_argument("--runs", type=int, help="override runs per variant (e.g. for smoke tests)")
    e.add_argument("--results", default="results")
    e.add_argument("--resume", metavar="RESULT_DIR", help="continue an interrupted experiment")
    e.add_argument("--plot", action="store_true", help="generate figures when done")
    e.add_argument("--figures", default="figures")
    e.add_argument("--template", default="lncs")
    e.set_defaults(func=_cmd_experiment)

    pl = sub.add_parser("plot", help="generate figures and tables from results")
    pl.add_argument("targets", nargs="*", help="result dir, experiment dir or experiment name")
    pl.add_argument("--all", action="store_true", help="latest result of every experiment")
    pl.add_argument("--results", default="results")
    pl.add_argument("--figures", default="figures")
    pl.add_argument("--template", default="lncs", choices=["ieee", "lncs", "a4", "slides"])
    pl.set_defaults(func=_cmd_plot)

    d = sub.add_parser("dependence", help="paired slow-vs-fast schedule figure over Exp. 3a, 3b and 4 (RQ3)")
    d.add_argument("--slow", default="a099", help="config suffix of the slow schedule")
    d.add_argument("--fast", default="a090", help="config suffix of the fast schedule")
    d.add_argument("--results", default="results")
    d.add_argument("--figures", default="figures")
    d.add_argument("--template", default="lncs", choices=["ieee", "lncs", "a4", "slides"])
    d.set_defaults(func=_cmd_dependence)

    s = sub.add_parser("showcase", help="export data for the presentation website (showcase/) and serve it")
    s.add_argument("--out", default="showcase", help="website directory (data.js is written here)")
    s.add_argument("--results", default="results")
    s.add_argument("--serve", action="store_true", help="serve the website on localhost")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-export", action="store_true", help="serve the existing data.js without re-exporting")
    s.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    s.add_argument("--video", action="store_true", help="also render the schedule race as MP4 (needs .[video])")
    s.set_defaults(func=_cmd_showcase)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
