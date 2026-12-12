"""The xT cell index (spec 3.3): the one array core, ``_get_cell_indexes`` and ``values_at_points`` against a hand
table of 4.153.0's cells, read on 4.153.0 (plan Task 1, step 4), not the ideal cells: the rule divides, multiplies and
truncates a float, so an edge can fall in the lower cell (w = 12: y = 7 · 68 / 12 gives cell 6, not 7). Fails when the
rule changes (rounding for truncation, another order of the operations, a lost clip), or ``_get_cell_indexes`` loses
its index, its name or its error on NaN."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.xthreat import ExpectedThreat
from silly_kicks.xthreat._grid import _get_cell_indexes
from silly_kicks.xthreat._physical import values_at_points

XS = [k * 105 / 16 for k in range(17)] + [-1.0, 110.0, 10.0]  # the cell edges (l = 16), outside, inside cell 1
X_CELLS = [*range(16), 15, 0, 15, 1]  # 10.0 * 16 / 105 = 1.52: truncation 1, rounding 2
YS = [k * 68 / 12 for k in range(13)] + [-5.0, 73.0]  # the cell edges (w = 12), then outside the pitch
Y_CELLS = [0, 1, 2, 3, 4, 5, 6, 6, 8, 9, 10, 11, 11, 0, 11]  # y = 7 · 68 / 12 gives 6


def _via_core(x, y):
    from silly_kicks.xthreat._grid import _cell_indexes_array

    return _cell_indexes_array(x, y, 16, 12)


def _via_series(x, y):
    return tuple(s.to_numpy() for s in _get_cell_indexes(pd.Series(x), pd.Series(y), 16, 12))


@pytest.mark.parametrize("cells", [_via_core, _via_series])
def test_the_rule_gives_the_hand_cells(cells):
    assert cells(np.array(XS), np.zeros(len(XS)))[0].tolist() == X_CELLS
    assert cells(np.zeros(len(YS)), np.array(YS))[1].tolist() == Y_CELLS


def test_get_cell_indexes_keeps_its_index_name_and_error():
    x = pd.Series([0.0, 52.5], index=[5, 9], name="start_x")
    xi, yj = _get_cell_indexes(x, x.rename("start_y"), 16, 12)
    assert (xi.index.tolist(), xi.name, yj.name, str(xi.dtype)) == ([5, 9], "start_x", "start_y", "int64")
    with pytest.raises(pd.errors.IntCastingNaNError):
        _get_cell_indexes(pd.Series([np.nan]), pd.Series([1.0]), 16, 12)


def test_values_at_points_reads_the_hand_cell_and_nan_for_a_nan_point():
    xt = ExpectedThreat(l=16, w=12)
    xt.xT = np.arange(192.0).reshape(12, 16)  # stored y-inverted: cell (1, 6) is row 11 - 6 = 5, column 1: 81
    got = values_at_points(xt, np.array([105 / 16, np.nan]), np.array([7 * 68 / 12, 1.0]))
    assert got[0] == 81.0 and np.isnan(got[1])


def test_a_float32_column_takes_the_float64_cell():
    """Fails when float32 coordinates take a path of their own: the one rule reads every dtype as float64 (ADR-141;
    ADR-106, float32 storage and float64 compute), as ``values_at_points`` does. A value at a cell edge (y = 11 * 68 /
    12 in float32) gets the float64 cell 10; 4.153.0's float32 Series arithmetic gave 11."""
    y = pd.Series([11 * 68 / 12], dtype="float32")
    assert _get_cell_indexes(pd.Series([50.0], dtype="float32"), y, 16, 12)[1].iloc[0] == 10
    assert int((y / 68.0 * 12).astype("int64").iloc[0]) == 11  # the case tells the two widths apart


def test_a_numeric_text_column_takes_the_cell_of_its_number():
    """Fails when an object column of numeric text takes a path of its own: the one reader reads numeric text as the
    float that it spells (ADR-141), so it gets the float64 cell. 4.153.0's Series arithmetic raised
    TypeError ("unsupported operand")."""
    cells = _get_cell_indexes(pd.Series(["50.0"], dtype=object), pd.Series(["30.0"], dtype=object), 16, 12)
    assert (cells[0].iloc[0], cells[1].iloc[0]) == (7, 5)  # 50 * 16 / 105 = 7.6; 30 * 12 / 68 = 5.3
