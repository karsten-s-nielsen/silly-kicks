"""An estimated keeper in the ``gkdv`` engine, in the reconstruction of ``gk_decision``, in ``pre_shot_gk_*`` and at
a goal kick (ADR-109). Each test makes a frame of a detection-aware provider and changes the ``visibility`` of the
defending keeper: a seen keeper gives the value and a false mark, an estimated one the same value and a true mark.

``test_keeper_position_reader_gate`` reads names in the code alone, so it stays green when a mark is wrong. These tests
hold the values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.id_compat import ids_match

_MARK = "gk_reads_estimate"
pytestmark = pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])


def _keeper_mask(frames: pd.DataFrame, player_id: object) -> np.ndarray:
    """Positional mask for the keeper rows of ``player_id`` (dtype-safe; numpy throughout so the
    fresh-RangeIndex of ``ids_match`` never mis-aligns against a labelled Series)."""
    return (
        frames["is_goalkeeper"].astype(bool).to_numpy()
        & ~frames["is_ball"].astype(bool).to_numpy()
        & ids_match(frames["player_id"], player_id).to_numpy()
    )


# --- the gkdv engine ------------------------------------------------------------------------------


@pytest.mark.parametrize("estimated", ["p1", "a1"])
def test_a_frame_with_an_estimated_keeper_is_scored_with_the_mark_of_each_keeper(provider, estimated):
    """``p1`` defends, ``a1`` is the keeper of the team with the ball. Each row has the mark of its own keeper."""
    from silly_kicks.gkdv import build_ghost_frames
    from tests.gkdv._fixtures import in_domain_frames
    from tests.tracking.test_ghost_gk import _fitted_model

    model = _fitted_model()[0]
    base = in_domain_frames()
    base["source_provider"] = provider
    base["visibility"] = True
    cf_seen, prov_seen, rep_seen = build_ghost_frames(base, model=model, home_team_id="1")
    assert rep_seen.n_frames_scored == 1, rep_seen.drop_reasons

    changed = base.copy()
    changed.loc[_keeper_mask(changed, estimated), "visibility"] = False
    cf, prov, rep = build_ghost_frames(changed, model=model, home_team_id="1")
    assert rep.n_frames_scored == 1 and rep.drop_reasons == {}
    pd.testing.assert_frame_equal(cf.drop(columns="visibility"), cf_seen.drop(columns="visibility"))
    pd.testing.assert_frame_equal(prov.drop(columns=_MARK), prov_seen.drop(columns=_MARK))
    assert prov[_MARK].dtype == "boolean" == prov_seen[_MARK].dtype
    assert set(prov["player_id"]) == {"p1", "a1"} and not prov_seen[_MARK].any()
    assert dict(zip(prov["player_id"], prov[_MARK], strict=True)) == {k: k == estimated for k in ("p1", "a1")}


@pytest.mark.parametrize(("player", "reason"), [("p1", "defending_gk_position_missing"), ("a1", None)])
def test_a_keeper_with_no_place_has_no_mark(provider, player, reason):
    """``p1`` defends, so the frame drops. ``a1`` is the keeper of the team with the ball: the frame counts."""
    from silly_kicks.gkdv import build_ghost_frames
    from silly_kicks.tracking import infer_ball_carrier
    from tests.gkdv._fixtures import in_domain_frames
    from tests.tracking.test_ghost_gk import _fitted_model

    # the end of each team comes from its keepers over the match: the second frame has the keeper
    pair = [in_domain_frames(frame_id=i).assign(time_seconds=900.0 + i) for i in (1, 2)]
    both = pd.concat(pair, ignore_index=True).assign(source_provider=provider, visibility=True)
    carrier = infer_ball_carrier(both)  # from the full frames: with a keeper gone the engine infers none
    keeper = _keeper_mask(both, player) & both["frame_id"].eq(1).to_numpy()
    both.loc[keeper, ["x", "y"]], both.loc[keeper, "visibility"] = np.nan, False
    _cf, prov, _rep = build_ghost_frames(both, model=_fitted_model()[0], home_team_id="1", carrier=carrier)
    first = prov[prov["frame_id"].eq(1)]
    if reason is None:
        assert first.set_index("player_id")[_MARK].isna().to_dict() == {"p1": False, "a1": True}
    else:
        assert first["drop_reason"].tolist() == [reason] and first[_MARK].isna().all()


# --- the reconstruction of gk_decision ------------------------------------------------------------


def test_the_options_of_an_estimated_keeper_come_with_the_mark(provider):
    from silly_kicks.gk_decision import GkDecisionParams, ReconstructedOptionSet
    from tests.gk_decision.test_reconstruct import _FakeXPass, _one_decision

    actions, frames = _one_decision()
    frames = frames.copy()
    frames["source_provider"] = provider
    frames["visibility"] = True

    def _rows(f):
        os_ = ReconstructedOptionSet(
            actions,
            f,
            xpass=_FakeXPass(),
            params=GkDecisionParams(),
            keeper_ids=["99"],
            frame_convention="per_action_ltr",
        )
        return os_.option_rows(), os_.drop_counts()

    seen, drops = _rows(frames)
    assert len(seen) >= 1 and "keeper_undetected" not in drops

    changed = frames.copy()
    changed.loc[_keeper_mask(changed, 99), "visibility"] = False
    estimated, drops_estimated = _rows(changed)
    assert drops_estimated == drops and sum(drops.values()) == 0
    pd.testing.assert_frame_equal(seen.drop(columns=_MARK), estimated.drop(columns=_MARK))
    assert seen[_MARK].dtype == "boolean" == estimated[_MARK].dtype
    assert not seen[_MARK].any() and estimated[_MARK].all()

    changed.loc[_keeper_mask(changed, 99), ["x", "y"]] = np.nan
    none, drops = _rows(changed)
    assert len(none) == 0 and {k: n for k, n in drops.items() if n} == {"keeper_position_missing": 1}


# --- pre_shot_gk_*: the values of an estimated keeper, and the mark -------------------------------

_SHOT_VALUES = {
    "pre_shot_gk_x": 104.0,
    "pre_shot_gk_y": 34.0,
    "pre_shot_gk_distance_to_goal": 1.0,
    "pre_shot_gk_distance_to_shot": 14.0,
    "pre_shot_gk_angle_to_shot_trajectory": 0.0,
    "pre_shot_gk_angle_off_goal_line": 0.0,
}
_SHOT_MARK = "pre_shot_gk_reads_estimate"


def _pre_shot_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """1 shot at (90,34), defending GK (team 2, player 99) at (104,34) in the linked frame -- the
    known-numeric geometry of ``test_features_standard.shot_actions_and_frames_with_gk``, tagged for
    the detection-aware provider."""
    from silly_kicks.spadl import config as spadlconfig

    actions = pd.DataFrame(
        {
            "action_id": [201],
            "period_id": [1],
            "time_seconds": [10.0],
            "team_id": [1],
            "player_id": [11],
            "type_id": [spadlconfig.actiontype_id["shot"]],
            "start_x": [90.0],
            "start_y": [34.0],
            "end_x": [105.0],
            "end_y": [34.0],
            "defending_gk_player_id": [99.0],
        }
    )

    def _row(player_id, team_id, *, is_ball, is_gk, x, y):
        return dict(
            game_id=1,
            period_id=1,
            frame_id=2000,
            time_seconds=10.0,
            frame_rate=25.0,
            player_id=player_id,
            team_id=team_id,
            is_ball=is_ball,
            is_goalkeeper=is_gk,
            x=x,
            y=y,
            z=float("nan"),
            speed=1.0,
            speed_source="native",
            ball_state="alive",
            team_attacking_direction="ltr",
            confidence=None,
            visibility=True,
            source_provider="skillcorner",
        )

    frames = pd.DataFrame(
        [
            _row(11, 1, is_ball=False, is_gk=False, x=90.0, y=34.0),
            _row(99, 2, is_ball=False, is_gk=True, x=104.0, y=34.0),
            _row(float("nan"), float("nan"), is_ball=True, is_gk=False, x=90.0, y=34.0),
        ]
    )
    return actions, frames


def _shot_row(actions, frames, *, atomic=False) -> pd.Series:
    """The row of the shot after both enrichers, with the Series of the mark beside the column."""
    from silly_kicks.atomic.tracking import features as atomic_features
    from silly_kicks.tracking import features as standard_features

    module = atomic_features if atomic else standard_features
    if atomic:
        actions = actions.rename(columns={"start_x": "x", "start_y": "y"}).drop(columns=["end_x", "end_y"])
        actions = actions.assign(dx=15.0, dy=0.0)
    out = module.add_pre_shot_gk_angle(module.add_pre_shot_gk_position(actions, frames), frames)
    assert out[_SHOT_MARK].dtype == "boolean"
    pd.testing.assert_series_equal(module.pre_shot_gk_reads_estimate(actions, frames), out[_SHOT_MARK])
    return out.iloc[0]


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("seen", [True, False])
def test_the_six_values_of_a_shot_come_with_the_mark(provider, seen, atomic):
    actions, frames = _pre_shot_fixture()
    frames["source_provider"] = provider
    frames.loc[_keeper_mask(frames, 99), "visibility"] = seen
    row = _shot_row(actions, frames, atomic=atomic)
    assert row[list(_SHOT_VALUES)].astype(float).to_dict() == pytest.approx(_SHOT_VALUES)
    assert row[_SHOT_MARK] == (not seen)


@pytest.mark.parametrize("case", ["no row", "no place", "no shot"])
def test_a_shot_with_no_place_of_the_keeper_has_no_value_and_no_mark(provider, case):
    actions, frames = _pre_shot_fixture()
    frames["source_provider"] = provider
    keeper = _keeper_mask(frames, 99)
    if case == "no row":
        frames = frames[~keeper].reset_index(drop=True)
    elif case == "no place":
        frames.loc[keeper, ["x", "y"]] = np.nan
        frames["visibility"] = frames["visibility"].astype(object)
        frames.loc[keeper, "visibility"] = None
    else:
        actions["type_id"] = 0
    row = _shot_row(actions, frames)
    assert row[[*_SHOT_VALUES, _SHOT_MARK]].isna().all()


@pytest.mark.parametrize("seen_first", [True, False])
def test_two_rows_of_one_keeper_give_the_seen_one(provider, seen_first):
    actions, frames = _pre_shot_fixture()
    frames["source_provider"] = provider
    keeper = frames[_keeper_mask(frames, 99)]
    two = [keeper, keeper.assign(x=100.0, visibility=False)]
    rest = frames[~_keeper_mask(frames, 99)]
    row = _shot_row(actions, pd.concat([rest, *(two if seen_first else two[::-1])], ignore_index=True))
    assert row["pre_shot_gk_x"] == 104.0 and row[_SHOT_MARK] == False  # noqa: E712


@pytest.mark.parametrize("estimated", [99, 11])
def test_the_mark_speaks_of_the_keeper_that_the_value_reads(provider, estimated):
    """Both teams have a keeper in the frame. The mark is that of the keeper who defends, here player 99."""
    actions, frames = _pre_shot_fixture()
    frames["source_provider"] = provider
    frames.loc[frames["player_id"] == 11, "is_goalkeeper"] = True
    frames.loc[frames["player_id"] == estimated, "visibility"] = False
    row = _shot_row(actions, frames)
    assert row["pre_shot_gk_x"] == 104.0 and row[_SHOT_MARK] == (estimated == 99)


def test_a_flag_that_is_missing_in_every_row_raises(provider):
    from silly_kicks.tracking.features import add_pre_shot_gk_position

    actions, frames = _pre_shot_fixture()
    with pytest.raises(ValueError, match="discarded"):
        add_pre_shot_gk_position(actions, frames.assign(source_provider=provider, visibility=None))


# --- the place of a goal kick (add_restart_coordinates) ------------------------------------------


@pytest.mark.parametrize(("seen", "source"), [(True, "tracking_gk"), (False, "restart_prior")])
def test_the_place_of_a_goal_kick_is_the_rule_point_when_the_keeper_is_not_seen(provider, seen, source):
    from silly_kicks.spadl import add_restart_coordinates
    from silly_kicks.spadl import config as spadlconfig

    actions, frames = _pre_shot_fixture()
    goalkick = spadlconfig.actiontype_id["goalkick"]
    actions = actions.assign(game_id=1, team_id=2, player_id=99, type_id=goalkick, start_x=np.nan, start_y=np.nan)
    frames = frames.assign(
        source_provider=provider, team_attacking_direction=frames["team_id"].map({1: "ltr", 2: "rtl"})
    )
    frames.loc[_keeper_mask(frames, 99), "visibility"] = seen
    assert add_restart_coordinates(actions, frames=frames)["start_coord_source"].tolist() == [source]
