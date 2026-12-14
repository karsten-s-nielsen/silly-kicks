"""ADR-143 in gkdv: a row with no position (or no velocity) gives a missing result, never a made one.

* the gkdv DAS sum (``team_das``) is NaN on a frame that cannot be scored, not the ``0.0`` of an empty sum;
* The imposed keeper position: a NaN imposed keeper position gives the keeper no position, not the actual one (a made
  dose of 0);
* The nearest defender: with no keeper position, or a defender row with no position, the nearest defender is not known,
  so the nearest control frame gets a row with no position (its DAS is missing), never a made pick; each random
  control with no keeper position moves its defender by an unknown displacement, so that row has no position.

The planted NaN ghost is in ``test_engine.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from silly_kicks.gkdv import GkdvParams
from silly_kicks.gkdv._das_port import team_das
from silly_kicks.gkdv._probe import _substitute_defending_keeper, paired_vector_controls
from silly_kicks.tracking import resolve_defended_goals
from tests.gkdv.test_probe_layer1 import _frames_two_defenders, _targets_one_frame
from tests.tracking.test_das import _keeper_frames


def _defending_outfield(frames: pd.DataFrame) -> pd.DataFrame:
    return frames[(frames["team_id"] == 1).fillna(False) & ~frames["is_goalkeeper"].astype(bool)]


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
    targets = _targets_one_frame().assign(defending_team_id=2)  # the target names the other team
    out = _substitute_defending_keeper(frames, targets, np.array([np.nan]), np.array([np.nan]), params=GkdvParams())
    pd.testing.assert_frame_equal(out, frames)


# --- the nearest defender -----------------------------------------------------------------------------------------


def _nearest(frames: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    return paired_vector_controls(frames, targets, r=1, rng=np.random.default_rng(0))["nearest"]


def test_the_nearest_control_moves_the_nearest_defender_on_a_complete_frame():
    near = _defending_outfield(_nearest(_frames_two_defenders(), _targets_one_frame()))
    assert np.isfinite(near[["x", "y"]].to_numpy(dtype=float)).all()
    assert float(near.loc[near["player_id"] == 101, "x"].iloc[0]) == 16.0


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
    frames.loc[frames["player_id"] == 102, ["x", "y"]] = np.nan  # the far defender has no position
    near = _defending_outfield(_nearest(frames, _targets_one_frame()))
    # Released: 101 (the nearest finite row) was moved to (16, 44) although 102 might be nearer.
    assert not ((near["x"] == 16.0) & (near["y"] == 44.0)).any()
    assert near[["x", "y"]].isna().any(axis=1).sum() == 2  # 102 as given, plus the missing control row
