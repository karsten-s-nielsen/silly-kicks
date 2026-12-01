"""The VAEP goalscore feature counts the library goal rule, with dtype-safe sides (id_compat)."""

from __future__ import annotations

import pandas as pd

from silly_kicks.spadl import config as spc
from silly_kicks.vaep.features import goalscore


def _actions(rows):
    return pd.DataFrame(
        [
            {"game_id": 1, "period_id": 1, "time_seconds": float(i), "team_id": team, "type_name": t,
             "type_id": spc.actiontype_id[t], "result_name": r, "result_id": spc.result_id[r]}
            for i, (team, t, r) in enumerate(rows)
        ]
    )  # fmt: skip


def test_goalscore_counts_an_owngoal_on_a_bad_touch_for_the_other_team():
    acts = _actions([(1, "pass", "success"), (1, "bad_touch", "owngoal"), (2, "pass", "success")])
    out = goalscore([acts])
    assert out["goalscore_team"].tolist() == [0, 0, 1]
    assert out["goalscore_opponent"].tolist() == [0, 0, 0]


def test_goalscore_sides_of_mixed_id_dtype_are_one_team():
    acts = _actions([(363, "shot", "success"), ("363", "pass", "success"), (1, "pass", "success")])
    acts["team_id"] = pd.Series([363, "363", 1], dtype=object)
    out = goalscore([acts])
    assert out["goalscore_team"].tolist() == [0, 1, 0]
    assert out["goalscore_diff"].tolist() == [0, 1, -1]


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
