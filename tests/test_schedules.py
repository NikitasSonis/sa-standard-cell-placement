import pytest

from saplace.schedules import (
    ExponentialSchedule,
    LinearSchedule,
    QuenchSchedule,
    exponential_level_count,
    make_schedule,
)


def _levels(schedule, T0, T_min):
    T, n = T0, 0
    while T >= T_min * (1 - 1e-9):
        n += 1
        T = schedule.next_temperature(T)
    return n


def test_exponential_level_count_matches_simulation():
    for alpha in (0.7, 0.9, 0.95, 0.99):
        assert exponential_level_count(1000, 0.01, alpha) == _levels(ExponentialSchedule(alpha), 1000, 0.01)


def test_linear_matched_to_exponential_has_same_levels():
    lin = LinearSchedule(match_alpha=0.99).bind(1000, 0.01, 1000)
    assert _levels(lin, 1000, 0.01) == exponential_level_count(1000, 0.01, 0.99)


def test_quench_budget_matches_exponential_moves():
    q = QuenchSchedule(match_alpha=0.9).bind(1000, 0.01, 500)
    assert q.move_budget == exponential_level_count(1000, 0.01, 0.9) * 500
    assert q.next_temperature(5.0) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "exponential"},
        {"kind": "exponential", "alpha": 1.0},
        {"kind": "linear"},
        {"kind": "linear", "c": 1.0, "match_alpha": 0.9},
        {"kind": "linear", "c": -1.0},
        {"kind": "quench", "max_moves": 10, "match_alpha": 0.9},
        {"kind": "cubic"},
    ],
)
def test_invalid_schedules(kwargs):
    with pytest.raises(ValueError):
        make_schedule(**kwargs)
