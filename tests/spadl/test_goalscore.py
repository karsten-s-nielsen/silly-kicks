"""The VAEP goalscore feature counts the library goal rule, with dtype-safe sides (id_compat)."""

from __future__ import annotations

import pandas as pd
import pytest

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


_KINDS = ("Int64", "float64", "object", "string")


def _ids(ids, kind):
    return pd.Series([i if i is None else str(i) for i in ids] if kind in ("object", "string") else ids, dtype=kind)


@pytest.mark.parametrize("kind", _KINDS)
def test_a_teamless_row_is_missing_and_moves_no_side(kind):
    # owner ruling 143: a row with no team has no side; its goal and own goal count for no team; a team-less first row
    # picks no side
    acts = _actions([(1, "tackle", "success"), (1, "shot", "success"), (1, "bad_touch", "owngoal"),
                     (1, "pass", "success"), (2, "shot", "success"), (1, "pass", "success")])  # fmt: skip
    acts["team_id"] = _ids([None, None, None, 1, 2, 1], kind)
    out = goalscore([acts])
    assert out.isna().all(axis=1).tolist() == [True, True, True, False, False, False]
    assert out.iloc[3:].astype("int64").to_numpy().tolist() == [[0, 0, 0], [0, 0, 0], [0, 1, -1]]


@pytest.mark.parametrize("kind", ("int64", *_KINDS))
def test_an_all_team_table_keeps_its_values_and_int64(kind):
    acts = _actions([(1, "pass", "success"), (2, "shot", "success"), (1, "bad_touch", "owngoal"),
                     (2, "pass", "success")])  # fmt: skip
    acts["team_id"] = _ids([1, 2, 1, 2], kind)
    out = goalscore([acts])
    assert out.to_numpy().tolist() == [[0, 0, 0], [0, 0, 0], [0, 1, -1], [2, 0, 2]]
    assert (out.dtypes == "int64").all(), dict(out.dtypes)
