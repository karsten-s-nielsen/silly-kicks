"""ADR-141, the xT cell index : one path through the one reader, and a point with a
missing or infinite coordinate in no cell. Fails when a spelling takes another path than the float64 rule, when a point
with no cell gets one, or when a fit, a rating, a weighted count, the fit path's zones or a profile reads such a
point."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.xtgk._possession_value import flat_zones
from silly_kicks.xtgk._xg_reward import _weighted_cell_sum
from silly_kicks.xthreat import ExpectedThreat
from silly_kicks.xthreat._counterfactual_seam import destination_profiles
from silly_kicks.xthreat._grid import _cell_indexes_array, _get_cell_indexes
from tests.xthreat.test_zone_counts import _PASS, _SUCCESS, _actions, _row

XS = [0.0, 10.0, 52.5, 104.0, 110.0, -1.0]
YS = [0.0, 7 * 68 / 12, 34.0, 67.0, 73.0, -5.0]


@pytest.mark.parametrize(
    "spell",
    [
        lambda v: pd.Series(v, dtype="float64"),
        lambda v: pd.Series(v, dtype="Float64"),
        lambda v: pd.Series([repr(f) for f in v], dtype=object),  # numeric text: the float that it spells
    ],
    ids=["float64", "Float64", "text"],
)
def test_each_spelling_takes_the_one_float64_rule(spell):
    want = tuple(a.tolist() for a in _cell_indexes_array(np.array(XS), np.array(YS), 16, 12))
    got = tuple(s.to_numpy().tolist() for s in _get_cell_indexes(spell(XS), spell(YS), 16, 12))
    assert got == want


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, None], ids=["nan", "inf", "-inf", "None"])
def test_a_point_with_no_cell_is_refused_by_name(bad):
    x = pd.Series([10.0, bad], dtype=object if bad is None else "float64")
    with pytest.raises(pd.errors.IntCastingNaNError, match=r"^1 point\(s\) have a missing or infinite coordinate"):
        _get_cell_indexes(x, pd.Series([1.0, 1.0]), 16, 12)


def test_the_points_and_rows_with_a_cell():
    from silly_kicks.xthreat._grid import _in_cell, _rows_in_cells

    t = pd.DataFrame({"start_x": [1.0, np.inf, 3.0, np.nan], "start_y": [1.0, 1.0, -np.inf, 1.0], "k": [0, 1, 2, 3]})
    assert _in_cell(t["start_x"], t["start_y"]).tolist() == [True, False, False, False]
    assert _rows_in_cells(t, "start_x", "start_y")["k"].tolist() == [0]


def test_a_move_with_an_infinite_coordinate_is_no_example_and_has_no_rating():
    base = _actions()
    extra = pd.DataFrame(
        [_row(_PASS, _SUCCESS, np.inf, 30.0, 60.0, 30.0), _row(_PASS, _SUCCESS, 30.0, 30.0, 60.0, -np.inf)]
    )
    with_inf = pd.concat([base, extra], ignore_index=True)
    fitted = ExpectedThreat(l=16, w=12).fit(base)
    fitted_inf = ExpectedThreat(l=16, w=12).fit(with_inf)
    assert np.array_equal(fitted.xT, fitted_inf.xT)
    assert np.array_equal(fitted.transition_matrix, fitted_inf.transition_matrix)
    ratings = fitted_inf.rate(with_inf)
    assert np.isnan(ratings[-2:]).all()
    assert np.array_equal(ratings[:-2], fitted.rate(base), equal_nan=True)
    assert np.isfinite(ratings[:-2]).any()  # non-vacuity: the complete moves are rated


def test_the_weighted_count_leaves_out_a_point_with_no_cell():
    x, y, w = pd.Series([10.0, np.inf, 50.0]), pd.Series([10.0, 10.0, 30.0]), pd.Series([0.1, 0.5, 0.2])
    got = _weighted_cell_sum(x, y, w, 16, 12)
    keep = np.array([0, 2])
    assert np.array_equal(got, _weighted_cell_sum(x.iloc[keep], y.iloc[keep], w.iloc[keep], 16, 12))
    assert got.sum() == pytest.approx(0.3)


def test_the_fit_path_zones_map_an_infinite_coordinate_as_a_missing_one():
    zones = flat_zones(pd.Series([np.inf, np.nan, 0.0]), pd.Series([0.0, 0.0, 0.0]), 16, 12)
    assert zones.tolist() == [176, 176, 176]


def test_a_profile_of_an_origin_with_no_cell_is_missing():
    fitted = ExpectedThreat(l=16, w=12).fit(_actions())
    probabilities = destination_profiles(fitted, [10.0, np.inf], [10.0, 10.0]).probabilities
    assert np.isfinite(probabilities[0]).all() and probabilities[0].sum() > 0
    assert np.isnan(probabilities[1]).all()
