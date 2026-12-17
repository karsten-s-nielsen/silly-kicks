"""``_add_dribbles`` (every standard converter): no dribble across two games in one period, and none that leads to a
restart (ADR-146); one team spelled two ways is one team; teams above 2**53 stay apart (ADR-019)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig


# dribbles: no dribble across the boundary where two games meet in one period; one team, two
# spellings, is one team
def _two_row_game_boundary(team_b):
    return pd.DataFrame(
        {
            "game_id": [1, 2],
            "period_id": [1, 1],
            "action_id": [0, 0],
            "time_seconds": [10.0, 11.0],
            "team_id": [100, team_b],
            "player_id": [7, 8],
            "start_x": [40.0, 50.0],
            "start_y": [30.0, 30.0],
            "end_x": [45.0, 55.0],
            "end_y": [30.0, 30.0],
            "type_id": [spadlconfig.actiontype_id["pass"]] * 2,
            "result_id": [1, 1],
            "bodypart_id": [spadlconfig.bodypart_id["foot"]] * 2,
        }
    )


def test_no_dribble_across_two_games_in_one_period():
    from silly_kicks.spadl.base import _add_dribbles

    out = _add_dribbles(_two_row_game_boundary(100))
    assert (out["type_id"] == spadlconfig.actiontype_id["dribble"]).sum() == 0


@pytest.mark.parametrize(
    ("kind", "carries"),
    [("pass", 1), ("throw_in", 0), ("freekick_short", 0), ("corner_crossed", 0), ("goalkick", 0), ("shot_penalty", 0)],
)
def test_no_dribble_leads_to_a_restart(kind, carries):
    """The last action ends 5 m from the next one. Before a restart the ball is out of play: nobody carries it."""
    from silly_kicks.spadl.base import _add_dribbles

    rows = _two_row_game_boundary(100).assign(game_id=1, action_id=[0, 1])
    rows.loc[1, "type_id"] = spadlconfig.actiontype_id[kind]
    assert (_add_dribbles(rows)["type_id"] == spadlconfig.actiontype_id["dribble"]).sum() == carries


def test_add_dribbles_treats_a_team_spelled_two_ways_as_one():
    from silly_kicks.spadl.base import _add_dribbles

    one = _two_row_game_boundary(100).assign(game_id=[1, 1], action_id=[0, 1])
    two = one.assign(team_id=pd.Series([100, "100"], dtype=object))
    assert len(_add_dribbles(two)) == len(_add_dribbles(one))


# at _add_dribbles: a row with no period sorts in the period of the row before it in its game (ADR-003), whatever the
# period column's dtype, with no warning on either pandas major
def test_add_dribbles_sorts_a_row_without_period_in_the_period_before_it():
    import warnings

    from silly_kicks.spadl.base import _add_dribbles

    rows = _two_row_game_boundary(100).assign(game_id=[1, 1], action_id=[0, 1], start_x=[40.0, 45.0])  # no dribble
    # the second row has no period (it takes the first row's), the first row has none (it takes the next row's), or no
    # row has one (nothing to fill from)
    for values in ([1, None], [None, 1], [None, None]):
        for dtype in ("float64", object, "Int64"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out = _add_dribbles(rows.assign(period_id=pd.Series(values, dtype=dtype)))
            assert out["action_id"].tolist() == [0, 1]
            assert out["start_x"].tolist() == [40.0, 45.0], (values, dtype)  # the row with no period keeps its place
    # the fill stays in its game: game 2 starts with a row with no period, which takes game 2's period, not game 1's
    # last one; and the row before comes first: periods [1, -, 2] with action_ids [0, 5, 2] read 1 for the middle row
    # (one point for every row, so no dribble; player_id tells the rows apart)
    one_point = {"start_x": 50.0, "start_y": 30.0, "end_x": 50.0, "end_y": 30.0}
    games = pd.DataFrame(
        {"game_id": [1, 1, 2, 2], "period_id": [1, 2, None, 1], "action_id": [0, 1, 0, 1], "player_id": [1, 2, 3, 4]}
    )
    order = pd.DataFrame(
        {"game_id": [1, 1, 1], "period_id": [1, None, 2], "action_id": [0, 5, 2], "player_id": [1, 2, 3]}
    )
    for frame, want in ((games, [1, 2, 3, 4]), (order, [1, 2, 3])):
        base = rows.iloc[[0] * len(frame)].reset_index(drop=True).assign(**one_point)
        out = _add_dribbles(base.assign(**{c: frame[c] for c in frame.columns}))
        assert out["player_id"].tolist() == want


# at _add_dribbles (every standard converter): teams 2**53 and 2**53 + 1 are two teams, no dribble
def test_add_dribbles_keeps_teams_above_2_53_apart():
    from silly_kicks.spadl.base import _add_dribbles

    a = _two_row_game_boundary(2**53 + 1).assign(game_id=[1, 1], action_id=[0, 1], team_id=[2**53, 2**53 + 1])
    assert a["team_id"].dtype == np.int64
    assert (_add_dribbles(a)["type_id"] == spadlconfig.actiontype_id["dribble"]).sum() == 0
