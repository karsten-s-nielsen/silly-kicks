import pandas as pd
from pandas import testing as tm

import silly_kicks.atomic.spadl as spadlcfg
import silly_kicks.atomic.spadl.config as atomicspadl
from silly_kicks.atomic.vaep import features as fs

xfns = [
    fs.actiontype,
    fs.actiontype_onehot,
    fs.bodypart,
    fs.bodypart_detailed,
    fs.bodypart_onehot,
    fs.bodypart_detailed_onehot,
    fs.team,
    fs.time,
    fs.time_delta,
    fs.location,
    fs.polar,
    fs.movement_polar,
    fs.direction,
    fs.goalscore,
]


def test_actiontype_includes_atomic_types() -> None:
    """Bug #950: actiontype must handle atomic-only action types."""
    from silly_kicks.atomic.vaep.features import actiontype

    receival_id = atomicspadl.actiontype_id["receival"]
    actions = pd.DataFrame(
        {
            "game_id": [1],
            "period_id": [1],
            "action_id": [0],
            "type_id": [receival_id],
        }
    )
    result = actiontype(actions)  # type: ignore[arg-type]  # @simple-decorated fn accepts a single Actions DataFrame at runtime
    # @simple wraps the column name as "actiontype_a0"
    assert "actiontype_a0" in result.columns
    assert result["actiontype_a0"].iloc[0] == "receival"


def test_same_index(atomic_spadl_actions: pd.DataFrame) -> None:
    """The feature generators should not change the index of the input dataframe."""
    atomic_spadl_actions.index += 10
    game_actions_with_names = spadlcfg.add_names(atomic_spadl_actions)
    gamestates = fs.gamestates(game_actions_with_names, 3)
    gamestates = fs.play_left_to_right(gamestates, 782)
    for fn in xfns:
        features = fn(gamestates)
        tm.assert_index_equal(features.index, atomic_spadl_actions.index)


def test_goalscore_counts_no_goal_of_the_shootout() -> None:
    """The owner (2026-11-19): a shoot-out atom (period 5) counts no goal; it holds the end score of the match."""
    from silly_kicks.atomic.vaep.features import goalscore

    actions = pd.DataFrame(
        {
            "game_id": [1] * 4,
            "period_id": [2, 5, 5, 5],
            "action_id": [0, 1, 2, 3],
            "team_id": [1, 2, 1, 2],
            "type_name": ["goal", "goal", "goal", "pass"],
        }
    )
    out = goalscore([actions])
    assert out["goalscore_team"].tolist() == [0, 0, 1, 0]
    assert out["goalscore_opponent"].tolist() == [0, 1, 0, 1]


def test_goalscore_counts_no_own_goal_of_the_shootout() -> None:
    """The owner (2026-11-19): no goal of a shoot-out atom, an own-goal atom included."""
    from silly_kicks.atomic.vaep.features import goalscore

    actions = pd.DataFrame(
        {
            "game_id": [1] * 3,
            "period_id": [2, 5, 5],
            "action_id": [0, 1, 2],
            "team_id": [1, 2, 1],
            "type_name": ["pass", "owngoal", "pass"],
        }
    )
    out = goalscore([actions])
    assert out["goalscore_team"].tolist() == [0, 0, 0]
    assert out["goalscore_opponent"].tolist() == [0, 0, 0]
