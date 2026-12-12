import numpy as np
import pandas as pd

import silly_kicks.atomic.spadl.utils as aspu
import silly_kicks.atomic.vaep.labels as alab
import silly_kicks.spadl.utils as spu
import silly_kicks.vaep.labels as lab


def test_scores(spadl_actions: pd.DataFrame) -> None:
    nr_actions = 10
    spadl_actions = spu.add_names(spadl_actions)
    scores = lab.scores(spadl_actions, nr_actions)
    assert len(scores) == len(spadl_actions)


def test_conceds(spadl_actions: pd.DataFrame) -> None:
    nr_actions = 10
    spadl_actions = spu.add_names(spadl_actions)
    concedes = lab.concedes(spadl_actions, nr_actions)
    assert len(concedes) == len(spadl_actions)


def test_atomic_scores(atomic_spadl_actions: pd.DataFrame) -> None:
    atomic_spadl_actions = aspu.add_names(atomic_spadl_actions)
    scores = alab.scores(atomic_spadl_actions, 10)
    assert len(scores) == len(atomic_spadl_actions)
    assert scores.columns.tolist() == ["scores"]
    assert scores.dtypes["scores"] is np.dtype(bool)


def test_atomic_concedes(atomic_spadl_actions: pd.DataFrame) -> None:
    atomic_spadl_actions = aspu.add_names(atomic_spadl_actions)
    concedes = alab.concedes(atomic_spadl_actions, 10)
    assert len(concedes) == len(atomic_spadl_actions)
    assert concedes.columns.tolist() == ["concedes"]


def test_scores_dtype(spadl_actions: pd.DataFrame) -> None:
    spadl_actions = spu.add_names(spadl_actions)
    scores = lab.scores(spadl_actions, 10)
    assert scores.dtypes["scores"] is np.dtype(bool)


def test_concedes_dtype(spadl_actions: pd.DataFrame) -> None:
    spadl_actions = spu.add_names(spadl_actions)
    concedes = lab.concedes(spadl_actions, 10)
    assert concedes.dtypes["concedes"] is np.dtype(bool)


def test_scores_xg(spadl_actions: pd.DataFrame) -> None:
    """xG-targeted labels should produce float scores."""
    spadl_actions = spu.add_names(spadl_actions)
    spadl_actions = spadl_actions.copy()
    spadl_actions["xg"] = 0.0
    shot_mask = spadl_actions["type_name"].str.contains("shot")
    spadl_actions.loc[shot_mask, "xg"] = 0.5
    scores = lab.scores(spadl_actions, 10, xg_column="xg")
    assert len(scores) == len(spadl_actions)
    assert scores["scores"].dtype == float


def test_save_from_shot(spadl_actions: pd.DataFrame) -> None:
    spadl_actions = spu.add_names(spadl_actions)
    result = lab.save_from_shot(spadl_actions)
    assert len(result) == len(spadl_actions)
    assert result.columns.tolist() == ["save_from_shot"]


def test_claim_from_cross(spadl_actions: pd.DataFrame) -> None:
    spadl_actions = spu.add_names(spadl_actions)
    result = lab.claim_from_cross(spadl_actions)
    assert len(result) == len(spadl_actions)
    assert result.columns.tolist() == ["claim_from_cross"]


def test_scores_backward_compat(spadl_actions: pd.DataFrame) -> None:
    """scores() without xg_column should produce binary labels."""
    spadl_actions = spu.add_names(spadl_actions)
    scores = lab.scores(spadl_actions, 10)
    assert scores["scores"].dtype == bool


def test_the_action_window_xg_label_holds_the_action_itself() -> None:
    """Fails when the action window's xG label leaves out the action itself: the scoring row's boolean label is True,
    and its xG label must hold its own xG (one window per mode, as the docstring of `scores` states)."""
    import pytest

    import silly_kicks.spadl.config as spadlconfig

    pass_id, shot_id = spadlconfig.actiontype_id["pass"], spadlconfig.actiontype_id["shot"]
    ok, own = spadlconfig.result_id["success"], spadlconfig.result_id["owngoal"]
    actions = pd.DataFrame(
        {
            "game_id": [1] * 5,
            "period_id": [1] * 5,
            "action_id": list(range(5)),
            "time_seconds": [10.0, 20.0, 30.0, 40.0, 50.0],
            "team_id": [1, 1, 1, 2, 2],
            "player_id": [11, 12, 13, 21, 22],
            "type_id": [pass_id, pass_id, shot_id, pass_id, pass_id],
            "result_id": [ok] * 5,
            "bodypart_id": [0] * 5,
            "start_x": [50.0] * 5,
            "start_y": [34.0] * 5,
            "end_x": [60.0] * 5,
            "end_y": [34.0] * 5,
            "xg": [0.0, 0.0, 0.40, 0.0, 0.0],
        }
    )
    assert lab.scores(actions, 3)["scores"].tolist() == [True, True, True, False, False]
    assert lab.scores(actions, 3, xg_column="xg")["scores"].tolist() == pytest.approx([0.40, 0.40, 0.40, 0.0, 0.0])
    owngoal = actions.assign(type_id=pass_id, result_id=[ok, ok, own, ok, ok])
    assert lab.concedes(owngoal, 3)["concedes"].tolist() == [True, True, True, False, False]
    got = lab.concedes(owngoal, 3, xg_column="xg")["concedes"].tolist()
    assert got == pytest.approx([0.40, 0.40, 0.40, 0.0, 0.0])


def test_the_action_window_xg_label_holds_an_action_with_no_team_id() -> None:
    """Fails when the xG label of a goal row, or of an own-goal row, with no team id leaves out the row itself: its
    boolean label holds the row whatever its team id, so its xG label must hold its own xG."""
    import pytest

    import silly_kicks.spadl.config as spadlconfig

    pass_id, shot_id = spadlconfig.actiontype_id["pass"], spadlconfig.actiontype_id["shot"]
    ok, own = spadlconfig.result_id["success"], spadlconfig.result_id["owngoal"]
    actions = pd.DataFrame(
        {
            "game_id": [1] * 5,
            "period_id": [1] * 5,
            "action_id": list(range(5)),
            "time_seconds": [10.0, 20.0, 30.0, 40.0, 50.0],
            "team_id": pd.Series([1, 1, None, 2, None], dtype=object),
            "player_id": [11, 12, 13, 21, 22],
            "type_id": [pass_id, pass_id, shot_id, pass_id, pass_id],
            "result_id": [ok, ok, ok, ok, own],
            "bodypart_id": [0] * 5,
            "start_x": [50.0] * 5,
            "start_y": [34.0] * 5,
            "end_x": [60.0] * 5,
            "end_y": [34.0] * 5,
            "xg": [0.0, 0.0, 0.40, 0.0, 0.25],
        }
    )
    assert bool(lab.scores(actions, 3)["scores"].iloc[2])
    assert lab.scores(actions, 3, xg_column="xg")["scores"].iloc[2] == pytest.approx(0.40)
    assert bool(lab.concedes(actions, 3)["concedes"].iloc[4])
    assert lab.concedes(actions, 3, xg_column="xg")["concedes"].iloc[4] == pytest.approx(0.25)
