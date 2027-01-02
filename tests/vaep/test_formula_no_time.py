"""The VAEP value of a row reads the gap to the previous action. A row with no time, and the row after it, have a value
where each place of that row between its neighbours gives the same one (ADR-141). Else the value is NaN, in each
spelling of a missing time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spc
from silly_kicks.typed_ids import to_typed_ids
from silly_kicks.vaep.formula import defensive_value, offensive_value, value
from tests.invariants._no_time import actions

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
            "game_id": "1",
            "period_id": 1,
            # R (row 3) is 30 s after the row before it, so the complete input gives R the "too long" value
            "time_seconds": [10.0, 12.0, 14.0, 44.0, 46.0, 48.0],
            "team_id": ["1", "1", "2", "2", "1", "1"],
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
def test_a_row_with_no_time_in_a_long_gap_has_no_value(spelling):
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
def test_in_a_table_with_no_time_the_first_row_alone_has_a_value(spelling):
    """Every row misses its time, so no gap is known; the first row has none before it."""
    dtype, missing = _SPELLINGS[spelling]
    acts = _actions()
    untimed = acts.assign(time_seconds=pd.Series([missing] * len(acts), index=acts.index, dtype=dtype))
    assert value(acts, _SCORES, _CONCEDES).notna().all().all()  # non-vacuous: the complete input gives each value
    for fn in (offensive_value, defensive_value):
        assert fn(untimed, _SCORES, _CONCEDES).isna().tolist() == [False] + [True] * 5
    assert value(untimed, _SCORES, _CONCEDES).isna().all(axis=1).tolist() == [False] + [True] * 5


def _of(table: pd.DataFrame, row: int) -> list:
    n = len(table)
    return value(to_typed_ids(table), _SCORES[:n], _CONCEDES[:n]).iloc[row].tolist()


@pytest.mark.parametrize(("gap", "known"), [(4, True), (10, True), (16, False), (20.001, False), (60, False)])
def test_the_row_after_one_with_no_time_reads_the_shortest_and_the_longest_gap(gap, known):
    """A gap above 10 s makes the chances before the action 0. R stands from 0 to ``gap`` seconds before the row."""
    got = _of(actions("1 pass 0", "1 pass ?", f"1 pass {gap}", "2 pass 70"), 2)
    want = _of(actions("1 pass 0", "1 pass 0", f"1 pass {min(gap, 10)}", "2 pass 70"), 2)
    assert np.isfinite(want).all()
    assert got == want if known else np.isnan(got).all()


def test_two_rows_with_no_time_can_stand_apart():
    """At each end of the gap the two stand at one second, and between the ends they can be 16 s apart."""
    assert np.isnan(_of(actions("1 pass 0", "1 pass ?", "1 pass ?", "1 pass 16"), 2)).all()


@pytest.mark.parametrize("kind", ["corner_crossed", "corner_short", "shot_penalty"])
def test_a_corner_and_a_penalty_read_no_gap(kind):
    """Their chance of a goal before the kick is fixed, and the chance to concede is not."""
    offensive, defensive, both = _of(actions("1 pass 0", "1 pass ?", f"1 {kind} 60"), 2)
    assert np.isfinite(offensive) and np.isnan([defensive, both]).all()


@pytest.mark.parametrize(
    ("rows", "row", "places"),
    [
        (("1 pass 99", "1 pass ?", "1 pass 0 P2", "2 pass 2 P2"), 2, (99, 130)),  # the last row before the break
        (("1 pass 99", "1 pass ? P2", "1 pass 8 P2", "2 pass 9 P2"), 2, (0, 8)),  # the first row after it, in reach
        (("1 pass 99", "1 pass ? P2", "1 pass 18 P2", "2 pass 19 P2"), 2, (0, 18)),  # and not in reach
        (("1 pass ?", "1 pass 16", "2 pass 18"), 0, (0, 16)),  # the first row of the table has no row before it
    ],
)
def test_a_row_with_no_time_at_an_edge(rows, row, places):
    table = actions(*rows)
    ends = [_of(actions(*(r.replace("?", str(second)) for r in rows)), row) for second in places]
    got = _of(table, row)
    assert got == ends[0] if ends[0] == ends[1] else np.isnan(got).all()
    if places == (99, 130):  # not the value after a short gap, which a missing time gave before
        short = _of(table.assign(time_seconds=[1.0, 2.0, 3.0, 4.0]), row)
        assert got != short


def test_a_row_with_no_time_and_no_period_has_no_value():
    table = actions("1 pass 0", "1 pass ?", "1 pass 5", "1 pass 6")
    assert np.isfinite(_of(table, 1)).all()  # the other side: with its period it has each value
    assert np.isnan(_of(table.assign(period_id=[1, np.nan, 1, 1]), 1)).all()
