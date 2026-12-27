from pathlib import Path

import pytest

from saplace.config import ConfigError, load_config, parse_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

BASE = {
    "name": "t",
    "runs": 2,
    "defaults": {
        "netlist": {"num_cells": 20, "num_nets": 30},
        "anneal": {"T0": 10, "T_min": 1},
        "schedule": {"kind": "exponential", "alpha": 0.9},
    },
    "variants": [{"id": "a"}, {"id": "b", "schedule": {"alpha": 0.5}, "netlist": {"num_nets": 40}}],
}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.runs == 20
    assert cfg.analysis.plots


def test_defaults_are_merged():
    cfg = parse_config(BASE)
    a, b = cfg.variants
    assert a.schedule.alpha == 0.9 and b.schedule.alpha == 0.5
    assert a.netlist.num_nets == 30 and b.netlist.num_nets == 40
    assert b.netlist.num_cells == 20 and b.label == "b"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["defaults"]["anneal"].update(bogus=1),
        lambda c: c.update(unknown=1),
        lambda c: c["variants"].append({"id": "a"}),
        lambda c: c["variants"].append({"id": "bad id"}),
        lambda c: c["defaults"]["schedule"].update(alpha=2.0),
        lambda c: c["defaults"]["anneal"].update(T0="hot"),
        lambda c: c.update(timing_mode="fast"),
        lambda c: c.update(analysis={"plots": ["nope"]}),
    ],
)
def test_invalid_configs(mutate):
    import copy

    raw = copy.deepcopy(BASE)
    mutate(raw)
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_with_runs_override():
    assert parse_config(BASE).with_runs(5).runs == 5


def test_circuit_seeds():
    cfg = parse_config({**BASE, "circuit_seeds": [7, 8]})
    assert cfg.runs_per_variant == 4
    assert cfg.circuit_of(3) == (1, 8)
    assert cfg.netlist_spec(cfg.variants[0], 3).seed == 8
    assert parse_config(BASE).netlist_spec(cfg.variants[0], 1).seed == 42
    for bad in ([], [1, 1], "x"):
        with pytest.raises(ConfigError):
            parse_config({**BASE, "circuit_seeds": bad})
