"""The H7 speed-up (spec 3.3): the ghost-GK feature row checked by hand on one small frame.

No twin of the per-frame loop stays in the tree; these values are computed by hand below. The scene: the keeper's team
(1) defends the x = 0 goal; four defenders, three attackers (two in the box), the other keeper, and the ball at
(30, 40). Each test fails when one feature's arithmetic changes (a changed split, median, hull, angle or velocity).
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking._ghost_gk import GHOST_GK_FEATURE_NAMES, extract_ghost_gk_features

_COLUMNS = ["game_id", "period_id", "frame_id", "time_seconds", "team_id", "player_id", "x", "y", "vx", "vy"]
_ROWS = [  # the ball, keeper 1, defenders 2..5 (team 1), attackers 6..8 (team 2), keeper 9 (team 2)
    (1, 3, 7, 12.5, pd.NA, pd.NA, 30.0, 40.0, 1.0, -2.0),
    (1, 3, 7, 12.5, 1, 1, 5.0, 34.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 1, 2, 20.0, 10.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 1, 3, 25.0, 30.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 1, 4, 30.0, 50.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 1, 5, 40.0, 60.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 2, 6, 10.0, 30.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 2, 7, 12.0, 40.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 2, 8, 35.0, 20.0, 0.0, 0.0),
    (1, 3, 7, 12.5, 2, 9, 100.0, 34.0, 0.0, 0.0),
]
_FRAME = pd.DataFrame(_ROWS, columns=_COLUMNS).assign(
    is_ball=[True] + [False] * 9, is_goalkeeper=[False, True] + [False] * 7 + [True]
)
_KW = {"score_diff": 1.0, "phase": 2, "ball_carrier_team_id": 1, "prev_defensive_line_x": 25.0}
_HAND = {  # the hull of the defenders is the triangle (20, 10), (40, 60), (30, 50): (25, 30) lies on its edge
    "ball_x": 30.0,
    "ball_y": 40.0,
    "ball_vx": 1.0,
    "ball_vy": -2.0,
    "ball_distance_to_goal": np.sqrt(30.0**2 + 6.0**2),
    "defensive_line_x": 27.5,
    "defensive_line_depth": 22.5,
    "defensive_line_width": 50.0,
    "attackers_in_box": 2,
    "nearest_attacker_to_goal_x": 10.0,
    "attacker_centroid_x": 19.0,
    "attacker_centroid_y": 30.0,
    "defenders_behind_ball": 2,
    "deepest_defender_x": 20.0,
    "phase": 2,
    "team_in_possession": 1.0,
    "score_diff": 1.0,
    "time_seconds": 12.5,
    "period_id": 2,
    "ball_to_goal_angle": np.arctan2(6.0, 30.0),
    "ball_to_nearest_attacker_dist": 18.0,
    "defending_team_compactness": 150.0,
    "ball_in_own_half": 1.0,
    "ball_speed": np.sqrt(5.0),
    "defensive_line_speed": 5.0,
    "defending_centroid_vx": 3.5,
}


def test_the_feature_row_equals_the_hand_values():
    """Fails when any of the 26 features changes its arithmetic (the order is ``GHOST_GK_FEATURE_NAMES``)."""
    got = extract_ghost_gk_features(_FRAME, gk_team_id=1, goal_x=0.0, prev_defending_centroid_x=27.0, dt=0.5, **_KW)
    assert list(got.columns) == list(GHOST_GK_FEATURE_NAMES)
    assert got.iloc[0].to_dict() == pytest.approx(_HAND, rel=0, abs=1e-12)


def test_the_point_reflected_frame_gives_the_same_row():
    """Fails when the goal-relative transform of either axis or of a velocity breaks (ADR-089: both axes flip)."""
    mirrored = _FRAME.assign(x=105.0 - _FRAME["x"], y=68.0 - _FRAME["y"], vx=-_FRAME["vx"], vy=-_FRAME["vy"])
    a = extract_ghost_gk_features(_FRAME, gk_team_id=1, goal_x=0.0, prev_defending_centroid_x=27.0, dt=0.5, **_KW)
    b = extract_ghost_gk_features(mirrored, gk_team_id=1, goal_x=105.0, prev_defending_centroid_x=27.0, dt=0.5, **_KW)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=1e-12)


def test_the_width_subtracts_in_the_stored_float32():
    """Fails when the defensive line's width is taken in float64 from float32 storage: 4.153.0 subtracted the column's
    own float32 maximum and minimum (``Series.max() - Series.min()``), and the upcast at the read (ADR-106) keeps it."""
    frame = _FRAME.assign(x=_FRAME["x"].astype(np.float32), y=(_FRAME["y"] + 0.1).astype(np.float32))
    got = extract_ghost_gk_features(frame, gk_team_id=1, goal_x=0.0, prev_defending_centroid_x=27.0, dt=0.5, **_KW)
    ys = frame["y"].to_numpy()[2:6]  # the four defenders
    assert got["defensive_line_width"].iloc[0] == float(ys.max() - ys.min()) == 50.0
    assert float(ys.astype(np.float64).max() - ys.astype(np.float64).min()) != 50.0  # the case tells the two apart


def test_a_masked_missing_time_in_every_row_serves_no_frame():
    """ADR-141, line B (4.153.0 raised ``TypeError``): a frame whose rows hold no time is no sample, so a
    ``Float64`` time with ``NA`` in every row serves no frame in the batch build."""
    from silly_kicks.tracking._ghost_gk import _extract_all_ghost_gk_features
    from tests.tracking.test_ghost_gk import _make_multi_frame_fixture

    frames = _make_multi_frame_fixture(n_frames=3)
    assert len(_extract_all_ghost_gk_features(frames, home_team_id=1)[0])  # non-vacuity: timed frames are served
    frames["time_seconds"] = pd.Series(pd.NA, index=frames.index, dtype="Float64")
    features, meta = _extract_all_ghost_gk_features(frames, home_team_id=1)
    assert features.empty and meta.empty


_MISSING = {"object None": None, "object pd.NA": pd.NA, "object NaN": np.nan, "Float64 NA": pd.NA}
_SINGLE = partial(extract_ghost_gk_features, gk_team_id=1, goal_x=0.0, prev_defending_centroid_x=27.0, dt=0.5, **_KW)


def _with(frame: pd.DataFrame, col: str, row: int, how: str) -> pd.DataFrame:
    """``frame`` with the value of ``col`` at position ``row`` replaced: a spelling of ``_MISSING``, "float NaN" (the
    reference, a float64 column), or a text (in an ``object`` column)."""
    s = frame[col].astype({"float NaN": np.float64, "Float64 NA": "Float64"}.get(how, object))
    s.iloc[row] = {**_MISSING, "float NaN": np.nan}.get(how, how)
    return frame.assign(**{col: s})


def _place(place: str):
    """The entry, the frames, the column and the row of ``place``: the ball's row, or the batch's first keeper."""
    from silly_kicks.tracking._ghost_gk import _extract_all_ghost_gk_features
    from tests.tracking.test_ghost_gk import _make_multi_frame_fixture

    entry, col = place.split(" ", 1)
    if entry == "single":
        return _SINGLE, _FRAME, col, 0
    frames = _make_multi_frame_fixture(n_frames=3)
    ball, keeper = frames["is_ball"].astype(bool), frames["is_goalkeeper"].astype(bool)
    row = np.flatnonzero(keeper & ~ball if col.startswith("keeper") else ball)[0]
    return partial(_extract_all_ghost_gk_features, home_team_id=1), frames, col.removeprefix("keeper "), row


def _same(a, b) -> None:
    for got, want in zip(*((x if isinstance(x, tuple) else (x,)) for x in (a, b)), strict=True):
        pd.testing.assert_frame_equal(got, want)


_PLACES = ["single x", "single vx", "batch x", "batch vx"]  # the ball's position and velocity, both entries


@pytest.mark.parametrize("how", list(_MISSING))
@pytest.mark.parametrize("place", [*_PLACES, "batch keeper x"])  # the batch keeper: its meta row's position
def test_a_missing_coordinate_reads_as_nan_in_every_spelling(place, how):
    """One meaning for a missing coordinate or velocity (ADR-141; the owner's ruling, 2026-12-08): each spelling gives
    the float-NaN outcome. Fails when a spelling raises (4.153.0: ``float(None)``) or answers apart."""
    run, frame, col, row = _place(place)
    _same(run(_with(frame, col, row, how)), run(_with(frame, col, row, "float NaN")))


@pytest.mark.parametrize("place", _PLACES)  # the batch keeper's x is read first by the goal-end resolution
def test_a_coordinate_text_reads_as_its_number_or_is_refused(place):
    """Fails when numeric text (``"30.0"``) answers apart from its number, or when a text with no number in it
    (``"abc"``) passes the read."""
    run, frame, col, row = _place(place)
    _same(run(_with(frame, col, row, str(float(frame[col].iloc[row])))), run(frame))
    with pytest.raises(ValueError, match="abc"):
        run(_with(frame, col, row, "abc"))


@pytest.mark.parametrize("how", ["float NaN", *_MISSING])
def test_the_single_frame_reads_its_time_from_any_row(how):
    """One rule for both entries (H7, ADR-141): the frame's time is the first time that one of its rows holds."""
    pd.testing.assert_frame_equal(_SINGLE(_with(_FRAME, "time_seconds", 0, how)), _SINGLE(_FRAME))
    assert _SINGLE(_FRAME.assign(time_seconds=np.nan))["time_seconds"].isna().all()  # no row holds one: missing
