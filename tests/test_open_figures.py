"""The search of the lowest and the highest value of a figure that hangs on an action with no time."""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks._open_figures import OpenFigure, figures_over_range
from tests.test_missing import _timed


def _wide_and_near(many: pd.DataFrame) -> pd.DataFrame:
    """Two figures of a team that a reader can count: ``wide``, the seconds from its first to its last action, and
    ``near``, its actions at most 5 s after the action before it. A team with one action has no ``wide``."""
    many = many.assign(near=many.groupby("game_id")["time_seconds"].diff().le(5.0))
    teams = many.groupby(["game_id", "team_id"])
    wide = teams["time_seconds"].max() - teams["time_seconds"].min()
    return pd.DataFrame({"wide": wide.where(teams.size() > 1), "near": teams["near"].sum()}).reset_index()


_SEARCHED = {
    "one action": ((0.0, None, 12.0), [("wide", 12.0, 12.0), ("near", 0, 1)]),
    "two in one gap": ((0.0, None, None, 10.0), [("near", 2, 3)]),
    "two in one gap, each far from the next": ((0.0, None, None, 15.003), [("near", 0, 2)]),
    # The three stand on two places at most, so the search does not see 5, 10 and 15 s with four near actions.
    "three in one gap": ((0.0, None, None, None, 20.0), [("near", 1, 3)]),
    "the last action": ((0.0, 3.0, None), [("wide", 3.0, 8.001), ("near", 1, 2)]),
    "two gaps": ((0.0, None, 12.0, None, 24.0), [("near", 0, 2)]),
}


@pytest.mark.parametrize("case", list(_SEARCHED))
def test_the_range_of_a_figure(case):
    """One team, with 0 s and 5 s as the limits. Fails when a place of the search is not there, or when the best places
    of two gaps do not go together."""
    times, want = _SEARCHED[case]
    table = _timed(*times, team_id="a")
    before = table.copy(deep=True)
    got = figures_over_range(table, _wide_and_near, {0.0, 5.0})
    want = [(name, low, high) for name, low, high in want if low != high]
    assert [(o.figure, round(o.lowest, 6), round(o.highest, 6)) for o in got] == want
    assert {(o.game_id, o.team_id, o.can_be_missing) for o in got} == {(7, "a", False)}
    pd.testing.assert_frame_equal(table, before)


def test_the_range_names_the_match_and_the_team_as_the_table_spells_them():
    """A match in two spellings, a complete match, and a match with no time at all."""
    one = _timed(0.0, None, 12.0, game_id=pd.Series([7, "7", 7], dtype=object), team_id=["a", "b", "b"])
    table = pd.concat([_timed(0.0, 9.0, game_id=5, team_id="a"), one, _timed(None, None, game_id=6, team_id="a")])
    got = figures_over_range(table, _wide_and_near, {0.0, 5.0})
    assert got == (
        OpenFigure(7, "b", "wide", 0.0, 12.0, False),
        OpenFigure(7, "b", "near", 0.0, 1.0, False),
    )


def test_a_table_with_no_missing_time_has_no_range():
    """Fails when a table that has each time is computed for a range."""

    def never(many):
        raise AssertionError("no figure is asked for")

    assert figures_over_range(_timed(0.0, 9.0, team_id="a"), never, {0.0, 5.0}) == ()


def test_a_figure_that_is_missing_at_a_place_alone_is_open():
    """The figure is 1 where the action is at most 5 s after the one before it, and else it has no value."""

    def near(many):
        first = many.groupby("game_id")["time_seconds"].diff().le(5.0).groupby(many["game_id"]).any()
        return pd.DataFrame({"game_id": first.index, "team_id": "a", "near": first.where(first).to_numpy(dtype=float)})

    (got,) = figures_over_range(_timed(0.0, None, 12.0, team_id="a"), near, {0.0, 5.0})
    assert got == OpenFigure(7, "a", "near", 1.0, 1.0, True)
