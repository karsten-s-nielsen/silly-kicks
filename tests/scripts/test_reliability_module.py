"""Task 7: the reliability kernels are a SHARED single source (``scripts._reliability``).

Two drivers reduce per-shard samples into the same ICC(1) / split-half / Type-II statistics -- the TF-52
team-KPI study and the TF-62 GK decision battery. This proves both drivers now bind the ONE
implementation (object identity) and that the move changed no value (seeded expectations captured from the
unmoved functions before the extraction).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from scripts import _reliability as r
from scripts import validate_corners as c
from scripts import validate_gk_decision as g
from scripts import validate_team_kpi_reliability as v
from silly_kicks._group_metrics import icc_one_way


def test_reliability_functions_are_shared():
    assert v.icc1 is r.icc1
    assert g.icc_test is c.icc_test is r.icc_test
    assert v.split_half_reliability is r.split_half_reliability
    assert v.type_ii_slope is r.type_ii_slope
    assert v.compare_providers is r.compare_providers


def test_the_two_forms_of_icc1_differ_by_a_group_of_one_value_alone():
    values = np.random.default_rng(7).normal(size=30) + np.repeat([0.0, 1.0, 3.0], 10)
    groups = np.repeat([0, 1, 2], 10)
    assert r.icc1(values, groups) == pytest.approx(icc_one_way(values, groups), rel=1e-12)
    values, groups = np.append(values, 9.0), np.append(groups, 3)
    assert abs(r.icc1(values, groups) - icc_one_way(values, groups)) > 0.01


def _seeded_samples() -> pd.DataFrame:
    """5 teams x 6 matches: a team-structured KPI + a structureless one (deterministic PCG64 stream)."""
    rng = np.random.default_rng(20260927)
    labels = [f"t{i}" for i in range(5)]
    teams = np.repeat(labels, 6)
    team_eff = {f"t{i}": float(val) for i, val in enumerate(rng.normal(0, 2, 5))}
    reliable = np.array([team_eff[t] + rng.normal(0, 0.3) for t in teams])
    noise = rng.normal(0, 2, len(teams))
    games = np.array([f"{t}_g{j}" for t in labels for j in range(6)])
    return pd.DataFrame({"team_id": teams, "game_id": games, "reliable": reliable, "noise": noise})


# Literal expectations captured from the UNMOVED functions BEFORE the extraction (plan Task 7 Step 0).
_XS = [
    -0.1270538547599662,
    0.1366446099104383,
    -0.30271324883916967,
    0.39573104837258927,
    -0.20815544484712356,
    0.7870700922012389,
    -0.7192199086682897,
    0.004960316350584543,
    -0.3095729468837365,
    0.6434234195019936,
    -0.028128859003025062,
    -0.3990585799653824,
]
_YS = [
    -0.2627026610410541,
    0.2427463076043863,
    -0.3764404756978399,
    0.8377063736611425,
    -0.46558302308095467,
    1.4517618929067024,
    -1.5502740748656623,
    0.03428527399912257,
    -0.5624189658812434,
    1.3195155879847953,
    -0.21084231743339962,
    -0.7857794767989867,
]


def test_reliability_values_unchanged():
    samples = _seeded_samples()
    teams = samples["team_id"].to_numpy()
    assert r.icc1(samples["reliable"].to_numpy(), teams) == pytest.approx(0.960127560812556)
    assert r.icc1(samples["noise"].to_numpy(), teams) == pytest.approx(0.030337583820999516)

    sh_rel = r.split_half_reliability(samples, "reliable")
    assert sh_rel["r"] == pytest.approx(0.9886331051031944)
    assert sh_rel["n_teams"] == 5
    sh_noise = r.split_half_reliability(samples, "noise")
    assert sh_noise["r"] == pytest.approx(-0.8845126568016232)
    assert sh_noise["n_teams"] == 5

    assert r.type_ii_slope(np.array(_XS), np.array(_YS)) == pytest.approx(1.9863317877940767)
    # A-36: it is the SMA/RMA slope sign(r)*sd(y)/sd(x), NOT the OLS slope r*sd(y)/sd(x) (the mislabel was fixed).
    x, y = np.array(_XS, dtype=float), np.array(_YS, dtype=float)
    rho = float(np.corrcoef(x, y)[0, 1])
    sma = float(np.sign(rho) * y.std() / x.std())
    ols = float(rho * y.std() / x.std())
    assert r.type_ii_slope(x, y) == pytest.approx(sma)
    assert abs(r.type_ii_slope(x, y) - ols) > 1e-6  # distinct from OLS (|r| < 1 here)

    reports = {
        "pa": {
            "reliability": {
                "per_kpi": {"k1": {"icc": 0.6, "split_half_r": 0.5}, "k2": {"icc": 0.2, "split_half_r": 0.1}}
            }
        },
        "pb": {
            "reliability": {
                "per_kpi": {"k1": {"icc": 0.65, "split_half_r": 0.55}, "k2": {"icc": -0.1, "split_half_r": 0.0}}
            }
        },
    }
    cmp = r.compare_providers(reports)
    assert cmp["n_providers"] == 2
    assert cmp["per_kpi"]["k1"]["poolable"] is True
    assert cmp["per_kpi"]["k1"]["icc_spread"] == pytest.approx(0.05)
    assert cmp["per_kpi"]["k2"]["poolable"] is False
    assert cmp["per_kpi"]["k2"]["icc_spread"] == pytest.approx(0.30)


def _made(seed: int, *, group_sd: float = 0.0, stratum_sd: float = 0.0, unit_sd: float = 0.4) -> tuple:
    """Rows of 60 groups of unequal size, crossed with 20 strata; the rows of one unit are alike."""
    rng = np.random.default_rng(seed)
    size = rng.integers(2, 16, 60)
    group = np.repeat(np.arange(60), size)
    stratum = rng.integers(0, 20, len(group))
    rows = rng.integers(1, 9, len(group))
    level = rng.normal(0, group_sd, 60)[group] + rng.normal(0, stratum_sd, 20)[stratum]
    level += rng.normal(0, unit_sd, len(group))
    unit = np.repeat(np.arange(len(group)), rows)
    return level[unit] + rng.normal(0, 1, len(unit)), group[unit], unit, stratum[unit]


@pytest.mark.parametrize("unit_sd", [0.0, 0.8])
def test_no_effect_of_the_group_is_found_as_often_as_the_level_says(unit_sd):
    """The defect of the leave-one-out residual: it found an effect in about half of the made sets that had none."""
    found = 0
    for seed in range(400):
        values, groups, units, strata = _made(seed, stratum_sd=1.0, unit_sd=unit_sd)
        found += r.icc_test(values, groups, units, strata=strata, n_orders=100, seed=seed)["p"] < 0.05
    assert 8 <= found <= 34  # 20 are expected; the limits hold in 998 of 1,000 such tests


def test_a_real_effect_of_the_group_is_found():
    held = [
        r.icc_test(*_made(s, group_sd=0.6)[:3], strata=_made(s, group_sd=0.6)[3], n_orders=100, seed=s)
        for s in range(20)
    ]
    assert sum(h["p"] < 0.05 for h in held) >= 18
    assert min(h["p"] for h in held) == pytest.approx(1 / 101)  # no order reaches it, and p is never 0
    assert np.mean([h["icc"] for h in held]) > np.mean([h["null_p95"] for h in held])


def test_the_level_of_a_stratum_changes_nothing():
    values, groups, units, strata = _made(3)
    level = np.random.default_rng(0).normal(0, 5, 20)[strata]
    one, two = (r.icc_test(v, groups, units, strata=strata, n_orders=50, seed=0) for v in (values, values + level))
    assert two["icc"] == pytest.approx(one["icc"]) and two["p"] == one["p"]


def test_the_icc_is_the_mean_product_of_two_units_of_one_group():
    """Again with loops: each unit is one residual, scaled by its effective number of rows in its stratum."""
    values, groups, units, strata = _made(5, unit_sd=0.8)
    got = r.icc_test(values, groups, units, strata=strata, n_orders=5, seed=0)
    of_unit: dict[int, list[float]] = {}
    for value, u in zip(values, units, strict=True):
        of_unit.setdefault(u, []).append(value)
    n = {u: len(v) / (1 + (len(v) - 1) * got["likeness_in_a_unit"]) for u, v in of_unit.items()}
    group, stratum = dict(zip(units, groups, strict=True)), dict(zip(units, strata, strict=True))
    by_group: dict[int, list[float]] = {}
    for s in set(strata):
        inside = [u for u in of_unit if stratum[u] == s]
        whole = sum(n[u] for u in inside)
        middle = sum(n[u] * np.mean(of_unit[u]) for u in inside) / whole
        for u in inside:
            scaled = (np.mean(of_unit[u]) - middle) / np.sqrt(1 / n[u] - 1 / whole)
            by_group.setdefault(group[u], []).append(scaled)
    products = [a * b for held in by_group.values() for a, b in itertools.combinations(held, 2)]
    square = np.mean([z * z for held in by_group.values() for z in held])
    assert got["icc"] == pytest.approx(np.mean(products) / square)


def test_an_order_stays_inside_its_stratum():
    values, groups, units, _strata = _made(5)
    got = r.icc_test(values, groups, units, strata=groups, n_orders=20, seed=0)
    assert got["null_p95"] == pytest.approx(got["icc"])  # with one group in each stratum no order can move a label


def test_a_unit_alone_in_its_stratum_has_no_residual():
    values, groups, units, strata = _made(3)
    strata = np.where(units == 0, 99, strata)
    held = units != 0
    got = r.icc_test(values, groups, units, strata=strata, n_orders=20, seed=0)
    assert (
        got["n_units"]
        == r.icc_test(values[held], groups[held], units[held], strata=strata[held], n_orders=20, seed=0)["n_units"]
    )


def test_a_unit_with_two_groups_is_refused_and_no_row_gives_no_number():
    with pytest.raises(ValueError, match="two groups"):
        r.icc_test([1.0, 2.0], ["a", "b"], ["u", "u"], n_orders=5, seed=0)
    empty = r.icc_test([], [], [], n_orders=5, seed=0)
    assert empty["n"] == 0 and np.isnan(empty["p"])
