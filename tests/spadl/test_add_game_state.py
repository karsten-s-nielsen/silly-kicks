"""Tests for add_game_state enrichment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config
from silly_kicks.spadl.utils import add_game_state


def _make_actions(events: list[tuple[str, str, str, int, float]]) -> pd.DataFrame:
    """Helper: create minimal SPADL actions from (team, type, result, period, time)."""
    rows = []
    for i, (team, type_name, result_name, period, time_s) in enumerate(events):
        rows.append(
            {
                "game_id": 1,
                "action_id": i,
                "team_id": team,
                "type_name": type_name,
                "result_name": result_name,
                "type_id": config.actiontype_id.get(type_name, 0),
                "result_id": config.result_id.get(result_name, 0),
                "period_id": period,
                "time_seconds": time_s,
                "start_x": 50.0,
                "start_y": 34.0,
                "end_x": 60.0,
                "end_y": 34.0,
                "bodypart_id": 0,
                "player_id": 100,
            }
        )
    return pd.DataFrame(rows)


class TestAddGameState:
    """Unit tests for add_game_state."""

    def test_all_drawing_no_goals(self):
        """Match with no goals -> all actions are 'drawing'."""
        actions = _make_actions(
            [
                ("A", "pass", "success", 1, 10.0),
                ("B", "pass", "fail", 1, 15.0),
                ("A", "shot", "fail", 1, 20.0),
            ]
        )
        result = add_game_state(actions)
        assert (result["game_state"] == "drawing").all()

    def test_winning_losing_after_goal(self):
        """After team A scores, A is winning and B is losing."""
        actions = _make_actions(
            [
                ("A", "pass", "success", 1, 10.0),
                ("A", "shot", "success", 1, 20.0),  # GOAL for A
                ("B", "pass", "success", 1, 25.0),  # B is losing
                ("A", "pass", "success", 1, 30.0),  # A is winning
            ]
        )
        result = add_game_state(actions)
        assert result.iloc[0]["game_state"] == "drawing"
        assert result.iloc[1]["game_state"] == "winning"  # inclusive
        assert result.iloc[2]["game_state"] == "losing"
        assert result.iloc[3]["game_state"] == "winning"

    def test_equalizer_returns_to_drawing(self):
        """After A scores then B equalizes, both are drawing."""
        actions = _make_actions(
            [
                ("A", "shot", "success", 1, 10.0),  # 1-0
                ("B", "pass", "success", 1, 15.0),  # B losing
                ("B", "shot", "success", 1, 20.0),  # 1-1 EQUALIZER
                ("A", "pass", "success", 1, 25.0),  # drawing
                ("B", "pass", "success", 1, 30.0),  # drawing
            ]
        )
        result = add_game_state(actions)
        assert result.iloc[0]["game_state"] == "winning"  # A scored
        assert result.iloc[1]["game_state"] == "losing"  # B before equalizer
        # B scored the equalizer: score is 1-1. From B's perspective:
        # acting_goals = goals_b = 1, opponent_goals = goals_a = 1 → diff = 0 → drawing
        assert result.iloc[2]["game_state"] == "drawing"  # B scored equalizer: 1-1
        assert result.iloc[3]["game_state"] == "drawing"
        assert result.iloc[4]["game_state"] == "drawing"

    def test_multiple_goals_cumulative(self):
        """Score tracks correctly through multiple goals."""
        actions = _make_actions(
            [
                ("A", "shot", "success", 1, 10.0),  # 1-0
                ("A", "shot", "success", 1, 20.0),  # 2-0
                ("B", "shot", "success", 1, 30.0),  # 2-1
                ("B", "shot", "success", 1, 40.0),  # 2-2
                ("B", "shot", "success", 1, 50.0),  # 2-3
                ("A", "pass", "success", 1, 55.0),  # A is losing
            ]
        )
        result = add_game_state(actions)
        assert result.iloc[0]["game_state"] == "winning"  # A 1-0
        assert result.iloc[1]["game_state"] == "winning"  # A 2-0
        assert result.iloc[2]["game_state"] == "losing"  # B scored 2-1, still losing
        assert result.iloc[3]["game_state"] == "drawing"  # B scored 2-2
        assert result.iloc[4]["game_state"] == "winning"  # B scored 2-3
        assert result.iloc[5]["game_state"] == "losing"  # A is now 2-3

    def test_works_with_type_id_only(self):
        """Works when only type_id/result_id are present (no name columns)."""
        actions = _make_actions(
            [
                ("A", "shot", "success", 1, 10.0),
                ("B", "pass", "success", 1, 15.0),
            ]
        )
        actions = actions.drop(columns=["type_name", "result_name"])
        result = add_game_state(actions)
        assert result.iloc[0]["game_state"] == "winning"
        assert result.iloc[1]["game_state"] == "losing"

    def test_single_team_all_drawing(self):
        """Edge case: only one team in actions (incomplete data)."""
        actions = _make_actions(
            [
                ("A", "pass", "success", 1, 10.0),
                ("A", "shot", "success", 1, 20.0),
            ]
        )
        result = add_game_state(actions)
        assert (result["game_state"] == "drawing").all()

    def test_cross_period_goals_accumulate(self):
        """Goals in period 1 carry into period 2."""
        actions = _make_actions(
            [
                ("A", "shot", "success", 1, 2700.0),  # Goal end of first half
                ("B", "pass", "success", 2, 5.0),  # Start of second half
            ]
        )
        result = add_game_state(actions)
        assert result.iloc[0]["game_state"] == "winning"
        assert result.iloc[1]["game_state"] == "losing"

    def test_failed_shot_not_a_goal(self):
        """Shots with result != success don't count as goals."""
        actions = _make_actions(
            [
                ("A", "shot", "fail", 1, 10.0),
                ("A", "shot", "offside", 1, 20.0),
                ("B", "pass", "success", 1, 25.0),
            ]
        )
        result = add_game_state(actions)
        assert (result["game_state"] == "drawing").all()

    def test_preserves_original_columns(self):
        """All original columns are preserved, game_state is appended."""
        actions = _make_actions(
            [
                ("A", "pass", "success", 1, 10.0),
            ]
        )
        original_cols = set(actions.columns)
        result = add_game_state(actions)
        assert original_cols.issubset(set(result.columns))
        assert "game_state" in result.columns

    def test_does_not_mutate_input(self):
        """Input DataFrame is not modified in place."""
        actions = _make_actions(
            [
                ("A", "shot", "success", 1, 10.0),
            ]
        )
        original_cols = list(actions.columns)
        _ = add_game_state(actions)
        assert list(actions.columns) == original_cols
        assert "game_state" not in actions.columns

    def test_a_goal_on_a_row_with_no_period_is_no_goal_of_the_match(self):
        """Owner ruling 135: a row with a missing period is out of the match (`spadl._goals.in_match_mask`, the one
        rule of every shoot-out reader), so its goal moves no score. 4.149.0 counted it."""
        for dtype, missing in (("Int64", pd.NA), ("float64", np.nan), ("object", None)):
            actions = _make_actions(
                [
                    ("A", "pass", "success", 1, 10.0),
                    ("A", "shot", "success", 1, 20.0),
                    ("B", "pass", "success", 1, 25.0),
                ]
            )
            actions["period_id"] = actions["period_id"].astype(pd.api.types.pandas_dtype(dtype))
            actions.loc[1, "period_id"] = missing
            result = add_game_state(actions)
            assert (result["game_state"] == "drawing").all(), dtype

    def test_importable_from_spadl(self):
        """add_game_state is importable from silly_kicks.spadl."""
        from silly_kicks.spadl import add_game_state as gs

        assert callable(gs)

    def test_output_column_values(self):
        """game_state column only contains the three valid values."""
        actions = _make_actions(
            [
                ("A", "shot", "success", 1, 10.0),
                ("B", "shot", "success", 1, 20.0),
                ("A", "pass", "success", 1, 25.0),
                ("B", "shot", "success", 1, 30.0),
            ]
        )
        result = add_game_state(actions)
        valid = {"winning", "losing", "drawing"}
        assert set(result["game_state"].unique()).issubset(valid)

    def test_empty_actions(self):
        """Empty DataFrame returns empty with game_state column."""
        actions = pd.DataFrame(
            columns=[
                "game_id",
                "action_id",
                "team_id",
                "type_name",
                "result_name",
                "type_id",
                "result_id",
                "period_id",
                "time_seconds",
            ]
        )
        result = add_game_state(actions)
        assert "game_state" in result.columns
        assert len(result) == 0


# ---- the library goal rule and dtype-safe sides (spadl/_goals.py, id_compat) --------------------


def _states(events):
    return add_game_state(_make_actions(events))["game_state"].tolist()


def test_add_game_state_penalty_goal_counts():
    events = [
        ("B", "pass", "success", 1, 5.0),
        ("A", "shot_penalty", "success", 1, 10.0),
        ("A", "pass", "success", 1, 20.0),
    ]
    assert _states(events)[2] == "winning"


def test_add_game_state_direct_freekick_goal_counts():
    assert _states([("A", "shot_freekick", "success", 1, 10.0), ("B", "pass", "success", 1, 20.0)])[1] == "losing"


def test_add_game_state_owngoal_on_bad_touch_counts_for_the_other_team():
    states = _states(
        [("A", "bad_touch", "owngoal", 1, 10.0), ("A", "pass", "success", 1, 20.0), ("B", "pass", "success", 1, 30.0)]
    )
    assert states[1:] == ["losing", "winning"]


@pytest.mark.parametrize("kick_type", ["shot_penalty", "shot"])
def test_add_game_state_shootout_kick_does_not_change_the_state(kick_type):
    # period 5 is the shoot-out: its kicks decide no score of the match, whatever shot type the converter gives
    events = [
        ("A", "pass", "success", 4, 10.0),
        ("B", "pass", "success", 4, 20.0),
        ("A", kick_type, "success", 5, 1.0),
        ("B", "pass", "success", 5, 2.0),
    ]
    assert _states(events) == ["drawing"] * 4


@pytest.mark.parametrize(
    ("team_ids", "expected"),
    [
        ([1, 2, "1", 2], ["winning", "losing", "winning", "losing"]),
        ([1, "1", 2, 2], ["winning", "winning", "losing", "losing"]),
        (["1", 1, 2, 2], ["winning", "winning", "losing", "losing"]),
    ],
)
def test_add_game_state_a_team_id_that_differs_only_in_dtype_is_one_team(team_ids, expected):
    # dtype-safe ids (ADR-019): 1 and "1" in an object team_id column name one team, in any row order
    acts = _make_actions(
        [("A", "shot", "success", 1, 10.0), ("B", "pass", "success", 1, 20.0), ("A", "pass", "success", 1, 30.0),
         ("B", "pass", "success", 1, 40.0)]
    )  # fmt: skip
    acts["team_id"] = pd.Series(team_ids, dtype=object)
    assert add_game_state(acts)["game_state"].tolist() == expected


def test_add_game_state_a_missing_result_is_no_goal():
    # a nullable result_id with a missing value on a row that is no goal: every row keeps the state of the score
    acts = _make_actions(
        [("A", "shot", "success", 1, 10.0), ("B", "pass", "success", 1, 20.0), ("A", "pass", "success", 1, 30.0)]
    )
    acts["result_id"] = pd.array([config.result_id["success"], pd.NA, config.result_id["success"]], dtype="Int64")
    assert add_game_state(acts.drop(columns=["result_name"]))["game_state"].tolist() == ["winning", "losing", "winning"]


def test_add_game_state_team_ids_of_mixed_dtype_give_one_side():
    acts = _make_actions(
        [("x", "shot", "success", 1, 10.0), ("x", "pass", "success", 1, 20.0), ("x", "pass", "success", 1, 30.0),
         ("y", "pass", "success", 1, 40.0)]
    )  # fmt: skip
    acts["team_id"] = pd.Series([363, 363.0, "363", 1], dtype=object)
    states = add_game_state(acts)["game_state"].tolist()
    assert states == ["winning", "winning", "winning", "losing"]


@pytest.mark.parametrize("kind", ["Int64", "float64", "object", "string"])
def test_add_game_state_a_teamless_row_is_missing(kind):
    # owner ruling 143 (ADR-003): a team-less row is missing; its goal and own goal, at a level score, move no side
    acts = _make_actions(
        [("A", "pass", "success", 1, 10.0), ("A", "shot", "success", 1, 15.0), ("B", "pass", "success", 1, 20.0),
         ("B", "bad_touch", "owngoal", 1, 25.0), ("A", "pass", "success", 1, 30.0), ("B", "shot", "success", 1, 35.0)]
    )  # fmt: skip
    ids = [1, None, 2, None, 1, 2]
    text = kind in ("object", "string")
    acts["team_id"] = pd.Series([np.nan if i is None else str(i) for i in ids] if text else ids, dtype=kind)
    states = [s if isinstance(s, str) else None for s in add_game_state(acts)["game_state"]]
    assert states == ["drawing", None, "drawing", None, "drawing", "winning"]
    states = [s if isinstance(s, str) else None for s in add_game_state(acts.iloc[:2])["game_state"]]
    assert states == ["drawing", None]
