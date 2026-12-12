"""A row with no time has no VAEP value (ADR-141, line B): its value reads the gap to the previous action.

The row's offensive, defensive and VAEP values are NaN in each spelling of a missing time. Every row before it keeps
its value; the row after it reads its time too (line E, L2), so that row is not pinned here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spc
from silly_kicks.vaep.formula import defensive_value, offensive_value, value

_SPELLINGS = {
    "float NaN": ("float64", np.nan),
    "object None": (object, None),
    "Float64 NA": ("Float64", pd.NA),
}
_R = 3


def _actions() -> pd.DataFrame:
    n = 6
    return pd.DataFrame(
        {
            "game_id": 1,
            "period_id": 1,
            # R (row 3) is 30 s after the row before it, so the complete input gives R the "too long" value
            "time_seconds": [10.0, 12.0, 14.0, 44.0, 46.0, 48.0],
            "team_id": [1, 1, 2, 2, 1, 1],
            "type_name": ["pass"] * n,
            "result_name": ["success"] * n,
            "type_id": spc.actiontype_id["pass"],
            "result_id": spc.result_id["success"],
        }
    )


def _untimed(spelling: str) -> pd.DataFrame:
    dtype, missing = _SPELLINGS[spelling]
    acts = _actions()
    time = acts["time_seconds"].astype(dtype)
    time.iloc[_R] = missing
    return acts.assign(time_seconds=time)


_SCORES = pd.Series([0.05, 0.06, 0.02, 0.03, 0.07, 0.08])
_CONCEDES = pd.Series([0.01, 0.02, 0.04, 0.05, 0.02, 0.01])


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
def test_a_row_with_no_time_has_no_value(spelling):
    complete, untimed = _actions(), _untimed(spelling)
    for fn in (offensive_value, defensive_value):
        want, got = fn(complete, _SCORES, _CONCEDES), fn(untimed, _SCORES, _CONCEDES)
        assert np.isfinite(want.iloc[_R])  # non-vacuous: the complete input gives R a value
        assert np.isnan(got.iloc[_R])
        np.testing.assert_array_equal(got.iloc[:_R].to_numpy(), want.iloc[:_R].to_numpy())
    both = value(untimed, _SCORES, _CONCEDES)
    assert both.iloc[_R].isna().all()
    np.testing.assert_array_equal(both.iloc[:_R].to_numpy(), value(complete, _SCORES, _CONCEDES).iloc[:_R].to_numpy())


def test_a_complete_input_keeps_its_values():
    acts = _actions()
    got = value(acts, _SCORES, _CONCEDES)
    # R is 30 s after the row before it: its previous odds are 0, so its offensive value is its own score
    assert got["offensive_value"].iloc[_R] == pytest.approx(_SCORES.iloc[_R])
    assert got.notna().all().all()


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
def test_a_table_with_no_time_has_no_value(spelling):
    """Every row misses its time, so no row has a value."""
    dtype, missing = _SPELLINGS[spelling]
    acts = _actions()
    untimed = acts.assign(time_seconds=pd.Series([missing] * len(acts), index=acts.index, dtype=dtype))
    assert value(acts, _SCORES, _CONCEDES).notna().all().all()  # non-vacuous: the complete input gives each value
    for fn in (offensive_value, defensive_value):
        assert fn(untimed, _SCORES, _CONCEDES).isna().all()
    assert value(untimed, _SCORES, _CONCEDES).isna().all().all()
