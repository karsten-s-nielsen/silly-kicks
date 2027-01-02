"""The VAEP goalscore feature counts the library goal rule, for the team of each row."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spc
from silly_kicks.typed_ids import to_typed_ids
from silly_kicks.vaep.features import goalscore


def _actions(rows):
    table = [
        {"game_id": 1, "period_id": 1, "time_seconds": float(i), "team_id": team, "type_name": t,
         "type_id": spc.actiontype_id[t], "result_name": r, "result_id": spc.result_id[r]}
        for i, (team, t, r) in enumerate(rows)
    ]  # fmt: skip
    return to_typed_ids(pd.DataFrame(table))


def test_goalscore_counts_an_owngoal_on_a_bad_touch_for_the_other_team():
    acts = _actions([(1, "pass", "success"), (1, "bad_touch", "owngoal"), (2, "pass", "success")])
    out = goalscore([acts])
    assert out["goalscore_team"].tolist() == [0, 0, 1]
    assert out["goalscore_opponent"].tolist() == [0, 0, 0]


def test_goalscore_counts_no_goal_of_the_shootout():
    # the owner (2026-11-19): a shoot-out row (period 5) counts no goal; it holds the end score of the match
    acts = _actions([(1, "shot", "success"), (2, "shot", "success"), (1, "shot", "success"), (2, "pass", "success")])
    acts["period_id"] = [2, 5, 5, 5]
    out = goalscore([acts])
    assert out["goalscore_team"].tolist() == [0, 0, 1, 0]
    assert out["goalscore_opponent"].tolist() == [0, 1, 0, 1]


def test_goalscore_counts_no_own_goal_of_the_shootout():
    # the owner (2026-11-19): no goal of a shoot-out row, an own goal included
    acts = _actions([(1, "pass", "success"), (2, "bad_touch", "owngoal"), (1, "pass", "success")])
    acts["period_id"] = [2, 5, 5]
    out = goalscore([acts])
    assert out["goalscore_team"].tolist() == [0, 0, 0]
    assert out["goalscore_opponent"].tolist() == [0, 0, 0]


@pytest.mark.parametrize("mark", [None, np.nan, pd.NA], ids=["none", "nan", "na"])
def test_a_teamless_row_is_missing_and_moves_no_side(mark):
    # owner ruling 143: a row with no team has no side; its goal and own goal count for no team; a team-less first row
    # picks no side
    acts = _actions([(1, "tackle", "success"), (1, "shot", "success"), (1, "bad_touch", "owngoal"),
                     (1, "pass", "success"), (2, "shot", "success"), (1, "pass", "success")])  # fmt: skip
    acts["team_id"] = pd.Series([mark, mark, mark, "1", "2", "1"], dtype=object)
    out = goalscore([acts])
    assert out.isna().all(axis=1).tolist() == [True, True, True, False, False, False]
    assert out.iloc[3:].astype("int64").to_numpy().tolist() == [[0, 0, 0], [0, 0, 0], [0, 1, -1]]


def test_an_all_team_table_keeps_its_values_and_int64():
    acts = _actions([(1, "pass", "success"), (2, "shot", "success"), (1, "bad_touch", "owngoal"),
                     (2, "pass", "success")])  # fmt: skip
    out = goalscore([acts])
    assert out.to_numpy().tolist() == [[0, 0, 0], [0, 0, 0], [0, 1, -1], [2, 0, 2]]
    assert (out.dtypes == "int64").all(), dict(out.dtypes)
