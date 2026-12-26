import numpy as np
import pandas as pd
import pytest
from pandas import testing as tm

import silly_kicks.spadl as spadl
import silly_kicks.spadl as spadlcfg
import silly_kicks.spadl.config as spadlconfig
import silly_kicks.spadl.utils as spu
from silly_kicks.atomic.spadl import convert_to_atomic
from silly_kicks.atomic.vaep import AtomicVAEP
from silly_kicks.atomic.vaep import features as atomic_fs
from silly_kicks.vaep import VAEP
from silly_kicks.vaep import features as fs

xfns = [
    fs.actiontype,
    fs.actiontype_onehot,
    fs.result,
    fs.result_onehot,
    fs.actiontype_result_onehot,
    fs.bodypart,
    fs.bodypart_detailed,
    fs.bodypart_onehot,
    fs.bodypart_detailed_onehot,
    fs.time,
    fs.startlocation,
    fs.endlocation,
    fs.startpolar,
    fs.endpolar,
    fs.movement,
    fs.team,
    fs.time_delta,
    fs.space_delta,
    fs.goalscore,
]


def test_same_index(spadl_actions: pd.DataFrame) -> None:
    """The feature generators should not change the index of the input dataframe."""
    spadl_actions = spadl_actions.set_index(spadl_actions.index + 10)
    game_actions_with_names = spadlcfg.add_names(spadl_actions)
    gamestates = fs.gamestates(game_actions_with_names, 3)
    gamestates = fs.play_left_to_right(gamestates, 782)
    for fn in xfns:
        features = fn(gamestates)
        tm.assert_index_equal(features.index, spadl_actions.index)


def test_actiontype(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    ltr_gamestates = fs.play_left_to_right(gamestates, 782)
    out = fs.actiontype(ltr_gamestates)
    assert out.shape == (len(spadl_actions), 3)


def test_actiontype_onehot(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    ltr_gamestates = fs.play_left_to_right(gamestates, 782)
    out = fs.actiontype_onehot(ltr_gamestates)
    assert out.shape == (len(spadl_actions), len(spadl.config.actiontypes) * 3)


def test_result(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    ltr_gamestates = fs.play_left_to_right(gamestates, 782)
    out = fs.result(ltr_gamestates)
    assert out.shape == (len(spadl_actions), 3)


def test_result_onehot(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    ltr_gamestates = fs.play_left_to_right(gamestates, 782)
    out = fs.result_onehot(ltr_gamestates)
    assert out.shape == (len(spadl_actions), len(spadl.config.results) * 3)


def test_actiontype_result_onehot(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    ltr_gamestates = fs.play_left_to_right(gamestates, 782)
    out = fs.actiontype_result_onehot(ltr_gamestates)
    assert out.shape == (
        len(spadl_actions),
        len(spadl.config.actiontypes) * len(spadl.config.results) * 3,
    )


def test_bodypart(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    ltr_gamestates = fs.play_left_to_right(gamestates, 782)
    out = fs.bodypart(ltr_gamestates)
    assert out.shape == (len(spadl_actions), 3)


def test_bodypart_onehot(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    ltr_gamestates = fs.play_left_to_right(gamestates, 782)
    out = fs.bodypart_onehot(ltr_gamestates)
    assert out.shape == (len(spadl_actions), 4 * 3)


def test_time(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    out = fs.time(gamestates)
    assert out.shape == (len(spadl_actions), 9)
    assert out.loc[0, "period_id_a0"] == 1
    assert out.loc[0, "time_seconds_a0"] == 0.533
    assert out.loc[0, "time_seconds_overall_a0"] == 0.533
    assert out.loc[200, "period_id_a0"] == 2
    assert out.loc[200, "time_seconds_a0"] == 0.671
    assert out.loc[200, "time_seconds_overall_a0"] == 0.671 + 45 * 60


def test_player_possession_time(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    out = fs.player_possession_time(gamestates)
    assert out.shape == (len(spadl_actions), len(gamestates))
    assert "player_possession_time_a0" in out.columns
    assert out.loc[0, "player_possession_time_a0"] == 0.0
    assert out.loc[1, "player_possession_time_a0"] == 0.0
    assert out.loc[2, "player_possession_time_a0"] == 0.881


def test_time_delta(spadl_actions: pd.DataFrame) -> None:
    gamestates = fs.gamestates(spadl_actions)
    out = fs.time_delta(gamestates)
    assert out.shape == (len(spadl_actions), 2)
    # Start of H1
    print(out)
    assert out.loc[0, "time_delta_1"] == 0.0
    assert out.loc[0, "time_delta_2"] == 0.0
    assert out.loc[1, "time_delta_1"] == 0.719
    assert out.loc[1, "time_delta_2"] == 0.719
    assert out.loc[2, "time_delta_1"] == 0.881
    assert out.loc[2, "time_delta_2"] == 1.6
    # Start of H2
    assert out.loc[200, "time_delta_1"] == 0.0
    assert out.loc[200, "time_delta_2"] == 0.0
    assert out.loc[201, "time_delta_1"] == 1.32
    assert out.loc[201, "time_delta_2"] == 1.32


def test_gamestates_reads_one_game_spelled_two_ways_as_one_game(spadl_actions: pd.DataFrame) -> None:
    """S2 (cycle 6): the game boundary and its grouping read canonical keys, so 7 and "7" are one game."""
    one = spadl_actions.head(8).reset_index(drop=True)
    two = one.assign(game_id=pd.Series([g if i % 2 else str(g) for i, g in enumerate(one["game_id"])], dtype=object))
    for a, b in zip(fs.gamestates(one, 3), fs.gamestates(two, 3), strict=True):
        tm.assert_frame_equal(a.drop(columns="game_id"), b.drop(columns="game_id"))


def test_gamestates_empty_dataframe() -> None:
    """Bug #507: gamestates should not crash on empty input."""
    empty_actions = pd.DataFrame(
        columns=[
            "game_id",
            "period_id",
            "action_id",
            "time_seconds",
            "team_id",
            "player_id",
            "start_x",
            "start_y",
            "end_x",
            "end_y",
            "type_id",
            "result_id",
            "bodypart_id",
            "type_name",
            "result_name",
            "bodypart_name",
        ]
    )
    result = fs.gamestates(empty_actions, nb_prev_actions=3)
    assert len(result) == 3
    for gs in result:
        assert len(gs) == 0


def test_result_onehot_prev_only(spadl_actions: pd.DataFrame) -> None:
    spadl_actions = spu.add_names(spadl_actions)
    gamestates = fs.gamestates(spadl_actions, nb_prev_actions=3)
    gamestates = fs.play_left_to_right(gamestates, spadl_actions.iloc[0].team_id)
    result = fs.result_onehot_prev_only(gamestates)
    a0_cols = [c for c in result.columns if c.endswith("_a0")]
    a1_cols = [c for c in result.columns if c.endswith("_a1")]
    assert len(a0_cols) == 0, f"Found a0 columns: {a0_cols}"
    assert len(a1_cols) > 0


def test_actiontype_result_onehot_prev_only(spadl_actions: pd.DataFrame) -> None:
    spadl_actions = spu.add_names(spadl_actions)
    gamestates = fs.gamestates(spadl_actions, nb_prev_actions=3)
    gamestates = fs.play_left_to_right(gamestates, spadl_actions.iloc[0].team_id)
    result = fs.actiontype_result_onehot_prev_only(gamestates)
    a0_cols = [c for c in result.columns if c.endswith("_a0")]
    a1_cols = [c for c in result.columns if c.endswith("_a1")]
    assert len(a0_cols) == 0
    assert len(a1_cols) > 0


def test_cross_zone(spadl_actions: pd.DataFrame):
    spadl_actions = spu.add_names(spadl_actions)
    gamestates = fs.gamestates(spadl_actions, nb_prev_actions=2)
    gamestates = fs.play_left_to_right(gamestates, spadl_actions.iloc[0].team_id)
    result = fs.cross_zone(gamestates)
    assert result.shape[0] == len(spadl_actions)
    # Should have 4 zone columns per gamestate
    zone_cols = [c for c in result.columns if "cross_zone" in c]
    assert len(zone_cols) >= 4


def test_assist_type(spadl_actions: pd.DataFrame):
    spadl_actions = spu.add_names(spadl_actions)
    gamestates = fs.gamestates(spadl_actions, nb_prev_actions=3)
    gamestates = fs.play_left_to_right(gamestates, spadl_actions.iloc[0].team_id)
    result = fs.assist_type(gamestates)
    assert result.shape[0] == len(spadl_actions)
    assist_cols = [c for c in result.columns if "assist_" in c]
    assert len(assist_cols) == 6


def test_actiontype_result_onehot_vectorized(spadl_actions: pd.DataFrame) -> None:
    spadl_actions = spu.add_names(spadl_actions)
    gamestates = fs.gamestates(spadl_actions, nb_prev_actions=2)
    gamestates = fs.play_left_to_right(gamestates, spadl_actions.iloc[0].team_id)
    result = fs.actiontype_result_onehot(gamestates)
    assert any("actiontype_pass_result_success" in c for c in result.columns)
    assert result.shape[0] == len(spadl_actions)


def test_a_possession_time_that_needs_a_missing_time_is_missing() -> None:
    """A possession time needs the action's time and the time of its player's dribble before it (line B, ADR-141).
    With one of them missing, the value is missing. Fails when such a row gets 0.0. The row after the action with no
    time needs that time too; the row of another player needs neither."""
    dribble, passing = spadlconfig.actiontype_id["dribble"], spadlconfig.actiontype_id["pass"]
    actions = pd.DataFrame(
        {
            "period_id": [1, 1, 1, 1, 1],
            "time_seconds": [10.0, 12.0, 13.0, 15.0, 20.0],
            "player_id": [7, 7, 7, 7, 8],
            "type_id": [dribble, dribble, dribble, passing, passing],
        }
    )
    complete = fs.player_possession_time([actions])["player_possession_time_a0"]
    assert complete.tolist() == [0.0, 2.0, 1.0, 2.0, 0.0]  # non-vacuity: rows 2 and 3 have a value
    untimed = actions.assign(time_seconds=[10.0, 12.0, np.nan, 15.0, 20.0])
    out = fs.player_possession_time([untimed])["player_possession_time_a0"]
    assert out.dtype == "float64"
    assert out.isna().tolist() == [False, False, True, True, False]
    assert out[[0, 1, 4]].tolist() == [0.0, 2.0, 0.0]


def test_a_possession_time_that_needs_a_missing_period_is_missing() -> None:
    """A row after its player's dribble needs both periods: is the dribble in its period (line B, ADR-141)?
    With one of them missing, the value is missing. Fails when such a row gets 0.0. The row of another player
    needs neither."""
    dribble, passing = spadlconfig.actiontype_id["dribble"], spadlconfig.actiontype_id["pass"]
    actions = pd.DataFrame(
        {
            "period_id": [1.0, 1.0, 1.0, 1.0],
            "time_seconds": [10.0, 12.0, 13.0, 15.0],
            "player_id": [7, 7, 7, 8],
            "type_id": [dribble, dribble, passing, passing],
        }
    )
    complete = fs.player_possession_time([actions])["player_possession_time_a0"]
    assert complete.tolist() == [0.0, 2.0, 1.0, 0.0]  # non-vacuity: rows 1 and 2 have a value
    no_period = actions.assign(period_id=[1.0, np.nan, 1.0, 1.0])
    out = fs.player_possession_time([no_period])["player_possession_time_a0"]
    assert out.isna().tolist() == [False, True, True, False]
    assert out[[0, 3]].tolist() == [0.0, 0.0]


def test_the_previous_states_of_an_action_with_no_period_are_missing() -> None:
    """An action with no period has no previous action (ADR-141, 3a): each feature of its previous states is
    missing, not the value that a missing input gives (a one-hot 0, an angle 0.0, team False). Its own features
    stay. Fails when such a row gets a value for a previous state. The other rows keep a value for each previous
    state."""
    dribble, passing = spadlconfig.actiontype_id["dribble"], spadlconfig.actiontype_id["pass"]
    actions = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1],
            "period_id": [1.0, 1.0, np.nan, 1.0],
            "time_seconds": [10.0, 12.0, 13.0, 15.0],
            "team_id": [5, 5, 5, 6],
            "player_id": [7, 7, 7, 8],
            "type_id": [passing, dribble, passing, passing],
            "result_id": [1, 1, 1, 0],
            "bodypart_id": [0, 0, 0, 0],
            "start_x": [50.0, 60.0, 70.0, 80.0],
            "start_y": [30.0, 30.0, 30.0, 30.0],
            "end_x": [60.0, 70.0, 80.0, 90.0],
            "end_y": [30.0, 30.0, 30.0, 30.0],
        }
    )
    states = fs.gamestates(actions, nb_prev_actions=3)
    for fn in (fs.actiontype_onehot, fs.result_onehot_prev_only, fs.startpolar, fs.team):
        out = fn(states)
        previous = [c for c in out.columns if not c.endswith("_a0")]
        assert previous, fn.__name__  # non-vacuity: the function has features of previous states
        assert np.isnan(out[previous].to_numpy(dtype="float64")[2]).all(), fn.__name__
        assert out.drop(index=2)[previous].notna().all().all(), fn.__name__
    possession = fs.player_possession_time(states)
    assert np.isnan(possession[["player_possession_time_a1", "player_possession_time_a2"]].to_numpy()[2]).all()
    assert fs.actiontype_onehot(states).loc[2, "actiontype_pass_a0"] == 1  # R's own features stay


@pytest.mark.parametrize("level", ["standard", "atomic"])
def test_the_features_of_a_game_with_an_action_of_no_period_join_with_one_dtype(game, actions, level) -> None:
    """The features of two games join (``pd.concat``) with one dtype per column, whether a game holds an action
    with no period or not, in either order, and a VAEP fit on the join runs (ADR-141, 3a). Each bool or integer
    feature of a previous state (``_a1``, ``_a2``, ``team_<i>``) is ``float64`` in every table; the row with no period
    is missing there. Fails when such a column is ``float64`` only in a game with an action of no period: the join
    with a complete game first then gives ``object`` columns, and the xgboost fit raises ``ValueError``. A feature
    of the action itself (``_a0``) follows the dtype of its input column: ``convert_to_atomic`` gives ``period_id``
    ``int64`` in a complete game and ``Int64`` where a period is missing, so ``period_id_a0`` is ``int64`` in one
    table and ``float64`` in the other. The test compares the dtypes of all other columns."""
    pytest.importorskip("xgboost")
    first = actions.assign(period_id=1.0)
    second = actions.assign(game_id=2, period_id=[np.nan if i == 20 else 1.0 for i in range(len(actions))])
    games = [(game, first), (pd.Series({"game_id": 2, "home_team_id": 100}), second)]
    model = VAEP
    if level == "atomic":  # convert_to_atomic reads original_event_id, which the shared fixture leaves out
        model = AtomicVAEP
        games = [(g, convert_to_atomic(a.assign(original_event_id=[None] * len(a)))) for g, a in games]
    features = [model().compute_features(g, a) for g, a in games]
    labels = [model().compute_labels(g, a) for g, a in games]
    own = ["period_id_a0"]  # the action's own period follows its input column
    assert features[0].drop(columns=own).dtypes.to_dict() == features[1].drop(columns=own).dtypes.to_dict()
    assert features[0]["team_1"].dtype == "float64"
    previous = [c for c in features[0].columns if c.endswith("_a1") and features[0][c].dtype == "float64"]
    assert previous  # non-vacuity: the flags of a previous state are ``float64`` in the complete game
    no_period = features[1].iloc[[int(np.flatnonzero(games[1][1]["period_id"].isna())[0])]]
    assert no_period[[*previous, "team_1"]].isna().all().all()
    for order in ([0, 1], [1, 0]):
        x = pd.concat([features[i] for i in order], ignore_index=True)
        y = pd.concat([labels[i] for i in order], ignore_index=True)
        assert not any(pd.api.types.is_object_dtype(d) for d in x.dtypes), order
        v = model()
        v.fit(x, y, random_state=0)
        g, acts = games[order[0]]
        assert len(v.rate(g, acts)) == len(acts)


@pytest.mark.parametrize("features", [fs, atomic_fs], ids=["standard", "atomic"])
@pytest.mark.parametrize("kind", ["Int64", "float64", "object", "string"])
def test_team_is_missing_where_one_of_the_two_team_ids_is_missing(features, kind) -> None:
    """With one of the two team ids missing it is not known whether the team is the same, so ``team_<i>`` is
    missing (line B, ADR-141), in each spelling of the missing id. Fails when such a row gets 1 or 0: 4.154.0
    gives False in a ``bool`` column for a ``float64`` or ``object`` id and ``<NA>`` in a ``boolean`` column for an
    ``Int64`` or ``string`` id, and ``ids_equal`` alone gives False in each. The other rows keep their value. The
    column is ``float64`` with and without a missing team id, and with a row of no period (no previous state:
    missing), so the features of two games join with that dtype; fails when the dtype depends on the rows. The
    atomic features take the same ``team`` (``silly_kicks/atomic/vaep/features.py`` imports it); the test calls
    both paths."""
    ids = [5, None, 5, 6]
    text = kind in ("object", "string")
    actions = pd.DataFrame({"game_id": 1, "period_id": 1, "action_id": range(4)})
    actions["team_id"] = pd.Series([i if i is None else str(i) for i in ids] if text else ids, dtype=kind)
    out = features.team(features.gamestates(actions, nb_prev_actions=2))["team_1"]
    assert out.dtype == "float64"
    assert out.isna().tolist() == [False, True, True, False]
    assert out[[0, 3]].tolist() == [1.0, 0.0]  # non-vacuity: row 0 is its own previous state, row 3 changed team
    complete = features.team(features.gamestates(actions.dropna(subset=["team_id"]), nb_prev_actions=2))["team_1"]
    assert complete.dtype == "float64"
    assert complete.tolist() == [1.0, 1.0, 0.0]
    assert pd.concat([out, complete], ignore_index=True).dtype == "float64"  # the join of two games
    assert pd.concat([complete, out], ignore_index=True).dtype == "float64"  # and in the other order
    full = [5, 5, 5, 6]
    no_period = actions.assign(
        team_id=pd.Series([str(i) for i in full] if text else full, dtype=kind),
        period_id=pd.array([1, pd.NA, 1, 1], dtype="Int64"),
    )
    without = features.team(features.gamestates(no_period, nb_prev_actions=2))["team_1"]
    assert without.dtype == "float64"
    assert without.isna().tolist() == [False, True, False, False]


@pytest.mark.parametrize("features", [fs, atomic_fs], ids=["standard", "atomic"])
def test_team_is_float64_for_a_plain_int64_team_id(features) -> None:
    """A plain ``int64`` team id (the spelling of most converters) holds no missing id; ``team_<i>`` is ``float64``
    there too, as in every table. Fails when it stays ``bool``, the dtype of 4.154.0 for this spelling."""
    actions = pd.DataFrame({"game_id": 1, "period_id": 1, "action_id": range(4), "team_id": [5, 5, 5, 6]})
    assert actions["team_id"].dtype == "int64"
    out = features.team(features.gamestates(actions, nb_prev_actions=2))["team_1"]
    assert out.dtype == "float64"
    assert out.tolist() == [1.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize(("feature", "side"), [(fs.startpolar, "start"), (fs.endpolar, "end")])
def test_an_action_with_no_place_has_no_angle_to_the_goal(feature, side) -> None:
    """No y, no x, the centre of the goal (0 / 0), the goal line beside it, and a place in the field."""
    places = {f"{side}_x": [50.0, np.nan, 105.0, 105.0, 94.0], f"{side}_y": [np.nan, 34.0, 34.0, 30.0, 20.0]}
    out = feature(pd.DataFrame(places))[f"{side}_angle_to_goal_a0"]
    assert out.isna().tolist() == [True, True, False, False, False]
    assert out.tolist()[2:] == [0.0, np.pi / 2, np.arctan(14.0 / 11.0)]
