"""``_add_dribbles`` (every standard converter): no dribble across two games in one period; one team spelled two
ways is one team; teams above 2**53 stay apart (ADR-019)."""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def test_add_dribbles_treats_a_team_spelled_two_ways_as_one():
    from silly_kicks.spadl.base import _add_dribbles

    one = _two_row_game_boundary(100).assign(game_id=[1, 1], action_id=[0, 1])
    two = one.assign(team_id=pd.Series([100, "100"], dtype=object))
    assert len(_add_dribbles(two)) == len(_add_dribbles(one))


# at _add_dribbles (every standard converter): teams 2**53 and 2**53 + 1 are two teams, no dribble
def test_add_dribbles_keeps_teams_above_2_53_apart():
    from silly_kicks.spadl.base import _add_dribbles

    a = _two_row_game_boundary(2**53 + 1).assign(game_id=[1, 1], action_id=[0, 1], team_id=[2**53, 2**53 + 1])
    assert a["team_id"].dtype == np.int64
    assert (_add_dribbles(a)["type_id"] == spadlconfig.actiontype_id["dribble"]).sum() == 0
