import gzip
import json
import shutil

import pandas as pd
import pytest

from saplace.config import PLOT_NAMES, parse_config
from saplace.runner import HISTORY_FILE, LATEST_FILE, RUN_FIELDS, frame_indices, run_experiment
from saplace.seeding import run_seed
from saplace.viz.load import load_results
from saplace.viz.report import generate_report

TINY = {
    "name": "tiny",
    "runs": 3,
    "base_seed": 9,
    "jobs": 1,
    "analysis": {"plots": list(PLOT_NAMES)},
    "defaults": {
        "netlist": {"num_cells": 16, "num_nets": 24, "locality": 0.5},
        "anneal": {"T0": 20, "T_min": 0.5, "moves_per_cell": 4, "validate": True},
        "schedule": {"kind": "exponential", "alpha": 0.8},
    },
    "variants": [
        {"id": "small", "label": "$N$=16"},
        {"id": "big", "label": "$N$=30", "netlist": {"num_cells": 30, "num_nets": 45},
         "anneal": {"T0": "auto"}},
        {"id": "lin", "schedule": {"kind": "linear", "match_alpha": 0.8}},
        {"id": "greedy", "schedule": {"kind": "quench", "match_alpha": 0.8}},
    ],
}


def test_seed_is_stable():
    assert run_seed(1, "a", 0) == run_seed(1, "a", 0)
    assert run_seed(1, "a", 0) != run_seed(1, "a", 1) != run_seed(1, "b", 0)


@pytest.fixture(scope="module")
def tiny_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    out = run_experiment(parse_config(TINY), root, log=lambda _: None)
    return root, out


def test_outputs(tiny_results):
    root, out = tiny_results
    runs = pd.read_csv(out / "runs.csv")
    assert list(runs.columns) == list(RUN_FIELDS)
    assert len(runs) == 4 * 3
    assert (runs["final_hpwl"] <= runs["initial_hpwl"]).all()
    assert runs["reference_hpwl"].notna().all()
    assert (root / "tiny" / LATEST_FILE).read_text() == out.name
    with gzip.open(out / HISTORY_FILE, "rt") as fh:
        history = pd.read_csv(fh)
    assert set(history["variant_id"]) == {"small", "big", "lin", "greedy"}
    assert not (out / "_parts").exists()
    assert len(list((out / "placements").glob("*.json"))) == 12
    placement = json.loads((out / "placements" / "small__run000.json").read_text())
    frames = placement["frames"]
    assert frames[-1]["slots"] == placement["final_slots"]
    assert frames[-1]["cost"] == placement["final_hpwl"]
    assert [f["step"] for f in frames] == sorted(f["step"] for f in frames)


def test_frame_indices():
    assert frame_indices(3, 10) == [0, 1, 2]
    idx = frame_indices(1000, 50)
    assert idx[0] == 0 and idx[-1] == 999 and len(idx) == 50


def test_reproducible_in_parallel(tiny_results, tmp_path):
    _, out = tiny_results
    cfg = parse_config({**TINY, "jobs": 2})
    out2 = run_experiment(cfg, tmp_path, log=lambda _: None)
    cols = ["variant_id", "run_id", "seed", "initial_hpwl", "final_hpwl", "total_iterations"]
    a = pd.read_csv(out / "runs.csv")[cols].sort_values(["variant_id", "run_id"]).reset_index(drop=True)
    b = pd.read_csv(out2 / "runs.csv")[cols].sort_values(["variant_id", "run_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_resume_completes_interrupted_experiment(tiny_results, tmp_path):
    """Rebuild a half-finished result dir (run 0 only) and check resume yields the full result."""
    _, full = tiny_results
    partial = tmp_path / "tiny" / "partial"
    (partial / "_parts").mkdir(parents=True)
    shutil.copytree(full / "netlists", partial / "netlists")
    shutil.copytree(full / "placements", partial / "placements")
    shutil.copy(full / "config.yaml", partial / "config.yaml")
    shutil.copy(full / "metadata.json", partial / "metadata.json")
    runs = pd.read_csv(full / "runs.csv")
    runs[runs["run_id"] == 0].to_csv(partial / "runs.csv", index=False)
    history = pd.read_csv(full / HISTORY_FILE)
    for (vid, rid), part in history[history["run_id"] == 0].groupby(["variant_id", "run_id"]):
        part.to_csv(partial / "_parts" / f"{vid}__run{rid:03d}.csv", index=False)

    executed = []
    run_experiment(parse_config(TINY), tmp_path, resume=partial, log=executed.append)
    progress = [m for m in executed if m.startswith("[")]
    assert len(progress) == 4 * 2  # only runs 1 and 2 were executed
    cols = ["variant_id", "run_id", "final_hpwl", "total_iterations"]
    a = runs[cols].sort_values(["variant_id", "run_id"]).reset_index(drop=True)
    b = pd.read_csv(partial / "runs.csv")[cols].sort_values(["variant_id", "run_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert (partial / HISTORY_FILE).exists()
    with pytest.raises(RuntimeError):
        run_experiment(parse_config(TINY), tmp_path, resume=partial, log=lambda _: None)


def test_multiple_circuits(tmp_path):
    raw = {**TINY, "runs": 2, "circuit_seeds": [1, 2, 3],
           "analysis": {"plots": ["generalization", "reference_gap", "quality_runtime"]}}
    out = run_experiment(parse_config(raw), tmp_path, log=lambda _: None)
    runs = pd.read_csv(out / "runs.csv")
    assert len(runs) == 4 * 2 * 3
    assert runs.groupby("variant_id")["run_id"].nunique().eq(6).all()
    seeds = runs.groupby("circuit_index")["netlist_seed"].unique()
    assert [list(s) for s in seeds] == [[1], [2], [3]]
    # small spec (shared by small/lin/greedy) and big spec, each on 3 circuits
    assert len(list((out / "netlists").glob("*.json"))) == 6
    assert runs["reference_ratio"].notna().all()

    written = generate_report(out, out_root=tmp_path / "fig", log=lambda _: None)
    names = {p.name for p in written}
    assert {"generalization.pdf", "generalization.tex", "reference_gap.pdf", "reference_gap.tex"} <= names
    assert "Friedman" in (tmp_path / "fig" / "tiny" / "generalization.tex").read_text()


def test_paired_gain():
    from saplace.viz.dependence import paired_gain

    slow = pd.DataFrame({"variant_id": ["a", "a", "b"], "run_id": [0, 1, 0], "num_cells": [10, 10, 20],
                         "final_hpwl": [90, 100, 50], "execution_time_sec": [10.0, 10.0, 4.0]})
    fast = pd.DataFrame({"variant_id": ["a", "a", "b"], "run_id": [1, 0, 0], "num_cells": [10, 10, 20],
                         "final_hpwl": [100, 100, 40], "execution_time_sec": [1.0, 1.0, 2.0]})
    g = paired_gain(slow, fast, "num_cells").set_index("variant_id")
    # paired by run_id: run 0 -> 100 vs 90 (10 %), run 1 -> 100 vs 100 (0 %)
    assert g.loc["a", "gain_pct_mean"] == 5.0
    assert g.loc["a", "slow_wins"] == 1
    assert g.loc["a", "time_factor"] == 10.0
    assert g.loc["b", "gain_pct_mean"] == -25.0  # slow schedule worse -> negative gain


def test_report(tiny_results, tmp_path):
    root, _ = tiny_results
    written = generate_report("tiny", results_root=root, out_root=tmp_path, log=lambda _: None)
    names = {p.name for p in written}
    for expected in ("summary.tex", "transitions.tex", "convergence_iteration.pdf", "acceptance_profile.pdf",
                     "wasted_exploration.pdf", "scaling.pdf", "density.pdf", "placement_small.png",
                     "scaling_fit.csv", "transition_sensitivity.tex"):
        assert expected in names
    assert all(p.exists() and p.stat().st_size > 0 for p in written)
    sens = pd.read_csv(tmp_path / "tiny" / "transition_sensitivity.csv")
    assert "greedy" not in set(sens["variant_id"])
    for _, g in sens.groupby("variant_id"):
        T = g.sort_values("threshold")["T_median"].dropna()
        assert T.is_monotonic_increasing  # a higher threshold is crossed earlier, i.e. at a higher T
    res = load_results("tiny", root)
    assert res.median_run("small") in {0, 1, 2}


def test_showcase_export_run(tiny_results):
    from saplace.showcase import _Exporter

    root, out = tiny_results
    ex = _Exporter(root)
    run = ex.runs[ex.add_run("tiny", "small")]
    placement = json.loads((out / "placements" / f"small__run{run['run_id']:03d}.json").read_text())
    frames = run["frames"]
    # the website starts from the random placement and ends on the recorded final placement
    assert frames[0] == {"it": 0, "T": 20.0, "cost": placement["initial_hpwl"], "slots": placement["initial_slots"]}
    assert frames[-1]["slots"] == placement["final_slots"] and frames[-1]["cost"] == run["final_hpwl"]
    assert run["run_id"] == load_results("tiny", root).median_run("small")
    assert len(run["history"]["it"]) == len(run["history"]["T"]) == len(run["history"]["uphill"]) > 0
    circuit = ex.circuits[run["circuit"]]
    assert run["reference_hpwl"] is not None and len(circuit["planted"]) == circuit["cells"] == 16
    assert run["stats"]["runs"] == 3
