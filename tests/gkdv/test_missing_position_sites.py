"""ADR-143 in gkdv: a row with no position (or no velocity) gives a missing result, never a made one.

* the gkdv DAS sum (``team_das``) is NaN on a frame that cannot be scored, not the ``0.0`` of an empty sum;
* The imposed keeper position: a NaN imposed keeper position gives the keeper no position, not the actual one (a made
  dose of 0);
* The nearest defender: with no keeper position, or a defender row with no position, the nearest defender is not known,
  so the nearest control frame gets a row with no position (its DAS is missing), never a made pick; each random
  control with no keeper position moves its defender by an unknown displacement, so that row has no position;
* The two arms (``delta_das``, ``delta_threat_suppression``): with one row with no position in both legs, whichever row
  it is, the delta is missing.

The planted NaN ghost is in ``test_engine.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.gkdv import GkdvParams, build_ghost_frames, delta_das, delta_threat_suppression
from silly_kicks.gkdv._das_port import team_das
from silly_kicks.gkdv._probe import _substitute_defending_keeper, paired_vector_controls
from silly_kicks.tracking import infer_ball_carrier, resolve_defended_goals
from tests.gkdv import test_arms as arms
from tests.gkdv._fixtures import multi_frame_in_domain
from tests.gkdv.test_probe_layer1 import _frames_two_defenders, _targets_one_frame
from tests.tracking.test_das import _keeper_frames
from tests.tracking.test_ghost_gk import _fitted_model


def _defending_outfield(frames: pd.DataFrame) -> pd.DataFrame:
    return frames[(frames["team_id"] == "1").fillna(False) & ~frames["is_goalkeeper"].astype(bool)]


# --- the gkdv DAS sum ----------------------------------------------------------------------------------------------


def test_team_das_is_nan_on_a_frame_that_cannot_be_scored():
    frames = _keeper_frames((1, 2))
    gap = (frames["player_id"] == "A3").to_numpy() & (frames["frame_id"] == 2).to_numpy()
    frames.loc[gap, "vx"] = np.nan  # a placed player with a position and no velocity
    gm = resolve_defended_goals(frames)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        live = team_das(frames[frames["frame_id"] == 1], attacking_team_id="Home", goal_map=gm)
        dead = team_das(frames[frames["frame_id"] == 2], attacking_team_id="Home", goal_map=gm)
    assert np.isfinite(live) and live > 0.0
    assert np.isnan(dead)


# --- the imposed keeper position ----------------------------------------------------------------------------------


def _substitute(imp_x: float, imp_y: float) -> pd.DataFrame:
    frames = _frames_two_defenders()
    return _substitute_defending_keeper(
        frames, _targets_one_frame(), np.array([imp_x]), np.array([imp_y]), params=GkdvParams()
    )


def _keeper(frames: pd.DataFrame) -> pd.Series:
    return frames.loc[frames["is_goalkeeper"].astype(bool)].iloc[0]


def test_a_nan_imposed_position_gives_the_keeper_no_position():
    moved = _keeper(_substitute(0.0, 34.0))
    assert (float(moved["x"]), float(moved["y"])) == (0.0, 34.0)  # a finite dose moves the keeper
    blank = _keeper(_substitute(np.nan, 34.0))
    assert np.isnan(float(blank["x"])) and np.isnan(float(blank["y"]))  # never the actual (4, 30)


def test_a_keeper_that_is_not_a_target_keeps_its_position():
    frames = _frames_two_defenders()
    targets = _targets_one_frame().assign(defending_team_id="2")  # the target names the other team
    out = _substitute_defending_keeper(frames, targets, np.array([np.nan]), np.array([np.nan]), params=GkdvParams())
    pd.testing.assert_frame_equal(out, frames)


# --- the nearest defender -----------------------------------------------------------------------------------------


def _nearest(frames: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    return paired_vector_controls(frames, targets, r=1, rng=np.random.default_rng(0))["nearest"]


def test_the_nearest_control_moves_the_nearest_defender_on_a_complete_frame():
    near = _defending_outfield(_nearest(_frames_two_defenders(), _targets_one_frame()))
    assert np.isfinite(near[["x", "y"]].to_numpy(dtype=float)).all()
    assert float(near.loc[near["player_id"] == "101", "x"].iloc[0]) == 16.0


def test_with_no_keeper_position_the_nearest_control_is_missing():
    targets = _targets_one_frame().assign(actual_x=np.nan, actual_y=np.nan)
    near = _defending_outfield(_nearest(_frames_two_defenders(), targets))
    assert near[["x", "y"]].isna().any(axis=1).sum() == 1  # one row with no position: the frame's DAS is missing
    original = _defending_outfield(_frames_two_defenders()).set_index("player_id")[["x", "y"]]
    finite = near.dropna(subset=["x", "y"]).set_index("player_id")[["x", "y"]]
    pd.testing.assert_frame_equal(finite, original.loc[finite.index])  # no defender moved to a made position


def test_with_no_keeper_position_each_random_control_is_missing():
    # The random controls move one defender by the keeper's displacement; with no keeper position that
    # displacement is not known, so the moved row gets no position (missing), never a made displacement.
    targets = _targets_one_frame().assign(actual_x=np.nan, actual_y=np.nan)
    controls = paired_vector_controls(_frames_two_defenders(), targets, r=2, rng=np.random.default_rng(0))
    original = _defending_outfield(_frames_two_defenders()).set_index("player_id")[["x", "y"]]
    for name in ("placebo_0", "placebo_1"):
        moved = _defending_outfield(controls[name])
        assert moved[["x", "y"]].isna().any(axis=1).sum() == 1, name
        finite = moved.dropna(subset=["x", "y"]).set_index("player_id")[["x", "y"]]
        pd.testing.assert_frame_equal(finite, original.loc[finite.index])


def test_on_a_complete_frame_each_random_control_moves_one_defender():
    controls = paired_vector_controls(_frames_two_defenders(), _targets_one_frame(), r=2, rng=np.random.default_rng(0))
    original = _defending_outfield(_frames_two_defenders()).set_index("player_id")[["x", "y"]]
    for name in ("placebo_0", "placebo_1"):
        moved = _defending_outfield(controls[name]).set_index("player_id")[["x", "y"]]
        assert np.isfinite(moved.to_numpy(dtype=float)).all(), name
        assert int((moved != original.loc[moved.index]).any(axis=1).sum()) == 1, name


def test_with_a_defender_row_with_no_position_the_nearest_control_is_missing():
    frames = _frames_two_defenders()
    frames.loc[frames["player_id"] == "102", ["x", "y"]] = np.nan  # the far defender has no position
    near = _defending_outfield(_nearest(frames, _targets_one_frame()))
    # Released: 101 (the nearest finite row) was moved to (16, 44) although 102 might be nearer.
    assert not ((near["x"] == 16.0) & (near["y"] == 44.0)).any()
    assert near[["x", "y"]].isna().any(axis=1).sum() == 2  # 102 as given, plus the missing control row


# --- the defending keeper of the domain ----------------------------------------------------------------------------


def _drop_reason_of_changed_frame(*, coords: tuple[str, ...] | None, give_carrier: bool) -> str:
    """The drop reason of frame 1 of two in-domain frames whose defending keeper ``p1`` changes in frame 1.

    ``coords`` names the coordinates of ``p1`` that are missing in frame 1; ``None`` takes its row away. The goal map
    is read from the frames before the change. ``give_carrier`` gives the carrier of the frames before the change, as
    a caller with its own carrier does; else the function infers it from the changed frames.
    """
    frames = multi_frame_in_domain(2)
    goal_map = resolve_defended_goals(frames)
    carrier = infer_ball_carrier(frames) if give_carrier else None
    keeper = (frames["player_id"] == "p1").to_numpy() & (frames["frame_id"] == 1).to_numpy()
    if coords is None:
        frames = frames[~keeper].reset_index(drop=True)
    else:
        frames.loc[keeper, list(coords)] = np.nan
    _cf, prov, report = build_ghost_frames(
        frames, model=_fitted_model()[0], home_team_id="1", goal_map=goal_map, carrier=carrier
    )
    reasons = dict(zip(prov["frame_id"], prov["drop_reason"], strict=True))
    assert pd.isna(reasons[0]), "the frame with a complete keeper row must stay in the domain"
    assert report.n_frames_scored + sum(report.drop_reasons.values()) == report.n_frames_in
    return reasons[1]


@pytest.mark.parametrize("coords", [("x", "y"), ("x",), ("y",)])
def test_a_keeper_row_with_no_position_is_dropped_as_position_missing(coords):
    # Released: the row with no position counted as no keeper, so the frame read as "no_defending_gk".
    assert _drop_reason_of_changed_frame(coords=coords, give_carrier=True) == "defending_gk_position_missing"


@pytest.mark.parametrize("give_carrier", [True, False])
def test_a_frame_with_no_keeper_row_keeps_no_defending_gk(give_carrier):
    assert _drop_reason_of_changed_frame(coords=None, give_carrier=give_carrier) == "no_defending_gk"


def test_with_the_inferred_carrier_a_keeper_row_with_no_position_has_no_possession():
    # Since 4.156.0 a player row with no position gives the frame no carrier, so the frame drops before the keeper
    # check: the possession is not known.
    assert _drop_reason_of_changed_frame(coords=("x", "y"), give_carrier=False) == "no_possession"


# --- the two arms --------------------------------------------------------------------------------------------------


def _threat(actual: pd.DataFrame, ghost: pd.DataFrame) -> float:
    return delta_threat_suppression(actual, ghost, attacking_team_id="2", xt=arms._fitted_xt(), goal_map=arms._GOAL_MAP)


def _das(actual: pd.DataFrame, ghost: pd.DataFrame) -> float:
    return delta_das(actual, ghost, attacking_team_id="2")


@pytest.mark.parametrize(
    ("arm", "leg", "keepers"),
    [
        (_threat, arms._frame, (arms.GK_ON_LINE, arms.GK_OUT_OF_POSITION)),
        (_das, arms._das_frames_with_carrier, (10.0, arms._GHOST_GK_X)),
    ],
    ids=["threat", "das"],
)
def test_an_arm_is_missing_where_one_row_has_no_position(arm, leg, keepers):
    actual, ghost = (leg(keeper) for keeper in keepers)
    assert np.isfinite(arm(actual, ghost)), "the complete frame must give a value"
    for row in range(len(actual)):  # the ball, a keeper or an outfield player, of either team
        gaps = [actual.copy(), ghost.copy()]
        for gap in gaps:
            gap.loc[gap.index[row], ["x", "y"]] = np.nan
        assert np.isnan(arm(*gaps)), f"row {row} with no position gave a value"
