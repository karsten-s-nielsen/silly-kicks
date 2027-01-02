"""The VAEP formula's "previous action was a goal" rule is the library goal rule (spadl/_goals.py)."""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.spadl import config as spc
from silly_kicks.vaep.formula import defensive_value, offensive_value


def _actions(type_name: str, result_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": ["1", "1"], "period_id": [1, 1], "time_seconds": [10.0, 12.0], "team_id": ["1", "2"],
            "type_name": [type_name, "pass"], "result_name": [result_name, "success"],
            "type_id": [spc.actiontype_id[type_name], spc.actiontype_id["pass"]],
            "result_id": [spc.result_id[result_name], spc.result_id["success"]],
        }
    )  # fmt: skip


@pytest.mark.parametrize(("type_name", "result_name"), [("shot", "success"), ("bad_touch", "owngoal")])
def test_the_action_after_a_goal_starts_from_zero(type_name, result_name):
    acts = _actions(type_name, result_name)
    scores, concedes = pd.Series([0.5, 0.3]), pd.Series([0.1, 0.2])
    assert offensive_value(acts, scores, concedes).iloc[1] == pytest.approx(0.3)
    assert defensive_value(acts, scores, concedes).iloc[1] == pytest.approx(-0.2)


def test_the_action_after_a_pass_reads_the_previous_odds():
    acts = _actions("pass", "success")
    scores, concedes = pd.Series([0.5, 0.3]), pd.Series([0.1, 0.2])
    assert offensive_value(acts, scores, concedes).iloc[1] == pytest.approx(0.3 - 0.1)
