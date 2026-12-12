import pandas as pd

import silly_kicks.atomic.spadl.utils as spu
import silly_kicks.atomic.vaep.labels as lab


def test_scores(atomic_spadl_actions: pd.DataFrame) -> None:
    nr_actions = 10
    atomic_spadl_actions = spu.add_names(atomic_spadl_actions)
    scores = lab.scores(atomic_spadl_actions, nr_actions)
    assert len(scores) == len(atomic_spadl_actions)


def test_conceds(atomic_spadl_actions: pd.DataFrame) -> None:
    nr_actions = 10
    atomic_spadl_actions = spu.add_names(atomic_spadl_actions)
    concedes = lab.concedes(atomic_spadl_actions, nr_actions)
    assert len(concedes) == len(atomic_spadl_actions)


def test_the_action_window_xg_label_holds_the_action_itself() -> None:
    """Fails when the atomic action window's xG label leaves out the action itself: the goal atom's boolean label is
    True, and its xG label must hold its own xG (one window per mode)."""
    import pytest

    import silly_kicks.atomic.spadl.config as atomicconfig

    pass_id, goal_id, owngoal_id = (atomicconfig.actiontype_id[n] for n in ("pass", "goal", "owngoal"))
    actions = pd.DataFrame(
        {
            "game_id": [1] * 5,
            "period_id": [1] * 5,
            "action_id": list(range(5)),
            "time_seconds": [10.0, 20.0, 30.0, 40.0, 50.0],
            "team_id": [1, 1, 1, 2, 2],
            "player_id": [11, 12, 13, 21, 22],
            "type_id": [pass_id, pass_id, goal_id, pass_id, pass_id],
            "bodypart_id": [0] * 5,
            "x": [50.0] * 5,
            "y": [34.0] * 5,
            "dx": [10.0] * 5,
            "dy": [0.0] * 5,
            "xg": [0.0, 0.0, 0.40, 0.0, 0.0],
        }
    )
    assert lab.scores(actions, 3)["scores"].tolist() == [True, True, True, False, False]
    assert lab.scores(actions, 3, xg_column="xg")["scores"].tolist() == pytest.approx([0.40, 0.40, 0.40, 0.0, 0.0])
    owngoal = actions.assign(type_id=[pass_id, pass_id, owngoal_id, pass_id, pass_id])
    assert lab.concedes(owngoal, 3)["concedes"].tolist() == [True, True, True, False, False]
    got = lab.concedes(owngoal, 3, xg_column="xg")["concedes"].tolist()
    assert got == pytest.approx([0.40, 0.40, 0.40, 0.0, 0.0])


def test_the_action_window_xg_label_holds_an_action_with_no_team_id() -> None:
    """Fails when the xG label of a goal atom, or of an own-goal atom, with no team id leaves out the atom itself: its
    boolean label holds the atom whatever its team id, so its xG label must hold its own xG."""
    import pytest

    import silly_kicks.atomic.spadl.config as atomicconfig

    pass_id, goal_id, owngoal_id = (atomicconfig.actiontype_id[n] for n in ("pass", "goal", "owngoal"))
    actions = pd.DataFrame(
        {
            "game_id": [1] * 5,
            "period_id": [1] * 5,
            "action_id": list(range(5)),
            "time_seconds": [10.0, 20.0, 30.0, 40.0, 50.0],
            "team_id": pd.Series([1, 1, None, 2, None], dtype=object),
            "player_id": [11, 12, 13, 21, 22],
            "type_id": [pass_id, pass_id, goal_id, pass_id, owngoal_id],
            "bodypart_id": [0] * 5,
            "x": [50.0] * 5,
            "y": [34.0] * 5,
            "dx": [10.0] * 5,
            "dy": [0.0] * 5,
            "xg": [0.0, 0.0, 0.40, 0.0, 0.25],
        }
    )
    assert bool(lab.scores(actions, 3)["scores"].iloc[2])
    assert lab.scores(actions, 3, xg_column="xg")["scores"].iloc[2] == pytest.approx(0.40)
    assert bool(lab.concedes(actions, 3)["concedes"].iloc[4])
    assert lab.concedes(actions, 3, xg_column="xg")["concedes"].iloc[4] == pytest.approx(0.25)
