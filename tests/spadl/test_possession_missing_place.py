"""ADR-141, line B: the possession of a row with no period or no time, for both ``add_possessions``.

A row with no period has none (``<NA>``). A row with no time has the possession that its place in the order gives. Where
one time in its range starts a possession and another does not, the possession is missing. A table with no missing
possession keeps ``int64``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.atomic.spadl import config as atomic_config
from silly_kicks.atomic.spadl.utils import add_possessions as atomic_add_possessions
from silly_kicks.spadl import config as spadl_config
from silly_kicks.spadl.utils import add_possessions

_BUILDERS = [
    pytest.param(add_possessions, spadl_config.actiontype_id["pass"], id="standard"),
    pytest.param(atomic_add_possessions, atomic_config.actiontype_id["pass"], id="atomic"),
]
_R = 4  # a row of the second spell (team 20)


def _table(pass_id: int) -> pd.DataFrame:
    """One game: four spells of three passes (teams 10, 20, 10, 20), two seconds apart, in period 1."""
    return pd.DataFrame(
        {
            "game_id": 1,
            "period_id": 1.0,
            "action_id": np.arange(12),
            "time_seconds": np.arange(12, dtype=np.float64) * 2.0,
            "team_id": np.repeat([10, 20, 10, 20], 3),
            "type_id": pass_id,
        }
    )


@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_complete_table_keeps_an_int64_possession_id(build, pass_id):
    got = build(_table(pass_id))
    assert got["possession_id"].dtype == np.int64
    assert got.set_index("action_id")["possession_id"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_row_with_no_time_has_the_possession_of_its_place(build, pass_id):
    table = _table(pass_id)
    complete = build(table)["possession_id"]
    table.loc[_R, "time_seconds"] = np.nan
    pd.testing.assert_series_equal(build(table)["possession_id"], complete)


@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_row_with_no_period_has_no_possession(build, pass_id):
    table = _table(pass_id)
    complete = build(table).set_index("action_id")["possession_id"]
    table.loc[_R, "period_id"] = np.nan
    got = build(table).set_index("action_id")["possession_id"]
    assert got.dtype == "Int64"
    assert pd.isna(got.loc[_R])
    others = got.drop(index=_R)
    assert others.notna().all()
    assert others.astype(np.int64).equals(complete.drop(index=_R).loc[others.index])


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_table_with_no_period_or_no_time_has_no_possession(build, pass_id, column):
    """Every row misses the value, so no row has a place in its period and no row has a possession."""
    table = _table(pass_id).assign(team_id=[10, 20] * 6)  # with a change of team at each row
    assert build(table)["possession_id"].nunique() == 12  # non-vacuous: the complete input gives a possession to each
    got = build(table.assign(**{column: np.nan}))
    assert len(got) == len(table)
    assert got["possession_id"].dtype == "Int64"
    assert got["possession_id"].isna().all()


def _numbers(build, pass_id: int, *rows: tuple, **options) -> list[int | None]:
    """The possession of each row ``(team, second, period 1)``, ``None`` where it is missing."""
    teams, seconds, periods = zip(*((*row, 1)[:3] for row in rows), strict=True)
    table = pd.DataFrame({"game_id": 1, "period_id": periods, "action_id": range(len(rows)), "type_id": pass_id})
    table = table.assign(time_seconds=np.array(seconds, dtype=float), team_id=teams)
    return [None if pd.isna(v) else int(v) for v in build(table, **options)["possession_id"]]


@pytest.mark.parametrize(
    ("after", "want"),
    [
        (6, [0, 0, 0, 0]),  # no place of the second action makes a gap of 7 s
        (7, [0, None, None, None]),  # each end makes one, the middle none
        (13, [0, None, None, None]),
        (14, [0, None, 1, 1]),  # each place makes one, before or after the action
        (20, [0, None, 1, 1]),
    ],
)
@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_gap_beside_an_action_with_no_time(build, pass_id, after, want):
    assert _numbers(build, pass_id, (1, 0), (1, None), (1, after), (1, after + 1)) == want


@pytest.mark.parametrize(
    ("rows", "want"),
    [
        ([(1, 0), (2, None), (2, 3), (1, 5)], [0, 1, 1, 2]),  # a change of team starts one at each place
        ([(1, 0), (2, None), (1, 20), (1, 21)], [0, 1, 2, 2]),  # and makes it one of its own in a long gap
        ([(1, 0), (2, None), (2, 9), (2, 10), (1, 11)], [0, None, 1, 1, 2]),  # alone, or with the rows after it
        ([(1, 0), (2, None), (2, None), (1, 40)], [0, 1, None, 2]),  # the second one is with the first, or alone
        (
            [(1, 0), (1, None), (1, 10), (1, 11), (2, 12), (2, 13)],
            [0, None, None, None, 1, 1],
        ),  # to the next sure start
        (
            [(1, 0), (1, None), (1, None), (1, 20), (2, 21)],
            [0, None, None, None, 1],
        ),  # two of them: 21 s for a sure one
        ([(1, 0), (1, None), (1, None), (1, 21), (2, 22)], [0, None, None, 1, 2]),
        ([(1, None), (1, 6), (1, 7)], [0, 0, 0]),  # the first action lies between 0 s and 6 s
        ([(1, None), (1, 8), (1, 9)], [None, 0, 0]),
        ([(1, 0), (1, None)], [0, None]),  # nothing ends the range of the last action
        ([(1, 99), (1, None), (2, 0, 2), (2, None, 2), (2, 1, 2)], [0, None, 1, 1, 1]),  # a period starts one
    ],
)
@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_the_possession_of_an_action_with_no_time(build, pass_id, rows, want):
    got = _numbers(build, pass_id, *rows)
    assert got == want


@pytest.mark.parametrize(
    ("rows", "want"),
    [
        ([(1, 0), (2, 1), (1, 2)], [0, 0, 0]),
        ([(1, 0), (2, 1), (1, None), (1, 2)], [0, 0, 0, 0]),  # team 1 is back after 1 s at most
        ([(1, 0), (2, 1), (1, None), (1, 6), (2, 9)], [0, None, None, None, 1]),  # back after 0 to 5 s
        ([(1, 0), (2, 1), (2, None), (2, 2), (1, 3.5)], [0, 1, 1, 1, 2]),  # back after 2.5 s
        ([(1, 90), (2, 0, 2), (1, 1, 2)], [0, 1, 2]),  # the last action before the break is no action before team 2
    ],
)
@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_the_brief_merge(build, pass_id, rows, want):
    got = _numbers(build, pass_id, *rows, merge_brief_opposing_actions=2, brief_window_seconds=2.0)
    assert got == want


@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_the_numbers_never_go_down_and_name_the_same_rows_at_each_place(build, pass_id):
    """Drawn tables, a third of the actions with no time: the numbers follow the order, and two rows with one number (or
    with two) are in one possession (or in two) of the complete table."""
    rng, missing = np.random.default_rng(12), 0
    for _ in range(60):
        n = int(rng.integers(5, 14))
        seconds = np.cumsum(rng.choice([0, 1, 3, 6, 8, 15], n)).astype(float)
        teams, periods = rng.choice([1, 1, 2], n), np.sort(rng.integers(1, 3, n))
        lost = rng.random(n) < 0.33
        whole = np.array(_numbers(build, pass_id, *zip(teams, seconds, periods, strict=True)))
        rows = zip(teams, np.where(lost, np.nan, seconds), periods, strict=True)
        got = np.array(_numbers(build, pass_id, *rows), dtype=float)
        if lost.all():
            continue
        held = np.flatnonzero(~np.isnan(got))
        missing += n - len(held)
        assert (np.diff(got[held]) >= 0).all()
        assert ((np.diff(got[held]) == 0) == (np.diff(whole[held]) == 0)).all()
    assert missing > 60  # and most of the tables have an open one


@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_with_no_limit_the_last_action_of_a_period_is_in_the_possession_before_it(build, pass_id):
    assert _numbers(build, pass_id, (1, 0), (1, None), max_gap_seconds=np.inf) == [0, 0]
