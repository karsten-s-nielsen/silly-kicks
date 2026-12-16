"""The checks on a table of tracking frames."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.frame_checks import (
    _BALL_OFF_PITCH_RATE_MAX,
    _PLAYER_OFF_PITCH_RATE_MAX,
    _TOL_BALL,
    geometry_rate_gate,
    rows_with_content,
    validate_keeper_count,
    validate_off_pitch_rows,
)


def test_a_player_row_and_a_ball_row_with_a_position_hold_something():
    rows = pd.DataFrame(
        {
            "is_ball": [False, False, True, True, True],
            "x": [50.0, np.nan, 50.0, np.nan, 50.0],
            "y": [34.0, np.nan, 34.0, np.nan, np.nan],
        },
        index=[7, 7, 3, 3, 3],  # the answer is by row, not by label
    )
    np.testing.assert_array_equal(rows_with_content(rows), [True, True, True, False, False])


def test_a_table_with_no_ball_flag_or_no_position_holds_something_on_each_row():
    rows = pd.DataFrame({"is_ball": [True, True], "x": [np.nan, 50.0], "y": [np.nan, 34.0]})
    for column in rows.columns:
        np.testing.assert_array_equal(rows_with_content(rows.drop(columns=column)), [True, True])


# --------------------------------------------------------------------------------------
# The geometry gate of a match. Its thresholds are calibrated on ten public matches.
# It catches a sign or origin break. It CANNOT see a wrong pitch dimension, and neither can
# the distance between actions and frames: both read the same metadata and move together.
# --------------------------------------------------------------------------------------
def test_tol_ball_is_calibrated_below_the_measured_headroom():
    """Calibration-PROVENANCE check (not a firing check -- the gate's firing is covered by
    test_a_wild_ball_is_excluded). The largest real ball excursion measured on the public 10 is
    9.00 m; the tolerance must sit above that (so clean data never trips) yet far below 30.0 m
    (which could not trip on any real break). This pins the calibrated VALUE, not the behaviour."""
    assert 9.0 < _TOL_BALL < 30.0
    assert _TOL_BALL == 15.0  # the specific calibrated value


def _rows(player_exc: np.ndarray, ball_exc: np.ndarray) -> pd.DataFrame:
    """Frames whose SPADL x sits `exc` metres beyond the goal line (0 = on-pitch)."""
    p = pd.DataFrame({"x": 105.0 + player_exc, "y": 34.0, "is_ball": False})
    b = pd.DataFrame({"x": 105.0 + ball_exc, "y": 34.0, "is_ball": True})
    return pd.concat([p, b], ignore_index=True)


def test_clean_match_passes():
    player = np.zeros(100_000)
    player[:86] = 5.0
    ball = np.zeros(5_000)
    report = geometry_rate_gate(_rows(player, ball))
    assert report.geometry_excluded is False


def test_catastrophic_break_is_excluded():
    player = np.zeros(100_000)
    player[:34_000] = 20.0
    report = geometry_rate_gate(_rows(player, np.zeros(5_000)))
    assert report.geometry_excluded is True
    assert "player" in report.geometry_reason


def test_a_wild_ball_is_excluded():
    ball = np.zeros(5_000)
    ball[:50] = 25.0
    report = geometry_rate_gate(_rows(np.zeros(100_000), ball))
    assert report.geometry_excluded is True
    assert "ball" in report.geometry_reason


def test_a_pitch_dimension_error_is_INVISIBLE_to_this_gate():
    """PINNED LIMITATION -- do not 'fix' this test.

    A 4 m pitch-length error produces player_frac(>3m) = 0.00095 against a clean worst of
    0.00086. It does not, and cannot, trip. The only instruments for pitch dims are provenance
    (spec 1.6.2) and asking SkillCorner. A gate that appeared to cover this would be worse than
    no gate at all.
    """
    player = np.zeros(100_000)
    player[:95] = 3.5
    report = geometry_rate_gate(_rows(player, np.zeros(5_000)))
    assert report.geometry_excluded is False
    # Referenced so the calibrated thresholds are pinned as import contract, not dead symbols.
    assert 0.0 < _PLAYER_OFF_PITCH_RATE_MAX < 1.0
    assert 0.0 < _BALL_OFF_PITCH_RATE_MAX < 1.0


def test_a_row_with_no_position_is_not_in_the_rates():
    """A match just over each limit stays over it when rows with no position come in."""
    player, ball = np.zeros(1_000), np.zeros(4_000)
    player[:6], ball[:3] = 5.0, 25.0
    frames = _rows(player, ball)
    nobody = pd.DataFrame({"x": np.nan, "y": np.nan, "is_ball": [True] * 9_000 + [False] * 9_000})
    with_nobody = geometry_rate_gate(pd.concat([frames, nobody], ignore_index=True))
    assert with_nobody == geometry_rate_gate(frames)
    assert "player" in with_nobody.geometry_reason and "ball" in with_nobody.geometry_reason


# --------------------------------------------------------------------------------------
# Rows far off the pitch: a warning and a count, never a change of a row
# --------------------------------------------------------------------------------------
def _two_rows(x, y, is_ball) -> pd.DataFrame:
    return pd.DataFrame({"x": [52.5, x], "y": [34.0, y], "is_ball": [False, is_ball]})


@pytest.mark.parametrize(
    ("x", "y", "is_ball"),
    [
        (-7.5, 34.0, False),  # a keeper behind the goal line
        (116.5, 34.0, False),
        (-14.5, 34.0, True),  # a ball out of play
        (52.5, 82.5, True),
        (np.nan, np.nan, False),  # no position is not off the pitch
        (np.nan, np.nan, True),
    ],
)
def test_a_row_inside_the_band_gives_no_warning(x, y, is_ball):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert validate_off_pitch_rows(_two_rows(x, y, is_ball)).n_rows == 0


@pytest.mark.parametrize(
    ("x", "y", "is_ball"),
    [(-13.0, 34.0, False), (118.0, 34.0, False), (-37.5, 34.0, True), (52.5, 83.5, True)],
)
def test_a_row_far_off_the_pitch_warns_and_counts(x, y, is_ball):
    frames = _two_rows(x, y, is_ball)
    with pytest.warns(UserWarning, match="1 row.* off-pitch"):
        diagnosis = validate_off_pitch_rows(frames)
    assert diagnosis.n_rows == 1
    pd.testing.assert_frame_equal(frames, _two_rows(x, y, is_ball))  # no row is moved or dropped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert validate_off_pitch_rows(frames, warn=False) == diagnosis


# --------------------------------------------------------------------------------------
# The keepers of a team: one or two
# --------------------------------------------------------------------------------------
def _team_sheet(**keepers: int) -> pd.DataFrame:
    """Four players of each team in two frames, and the ball. The first ``n`` players of a team are keepers."""
    rows = [
        {"game_id": 7, "team_id": team, "player_id": f"{team}{i}", "is_goalkeeper": i < n, "is_ball": False}
        for _frame in (0, 1)
        for team, n in keepers.items()
        for i in range(4)
    ]
    ball = {"game_id": 7, "team_id": None, "player_id": None, "is_goalkeeper": False, "is_ball": True}
    return pd.DataFrame([*rows, ball])


def test_one_or_two_keepers_give_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        diagnosis = validate_keeper_count(_team_sheet(home=1, away=2))
    assert (diagnosis.over, diagnosis.none) == ({}, ())


def test_no_keeper_or_more_than_two_warn_and_name_the_team():
    frames = _team_sheet(home=0, away=3, other=1).astype({"team_id": "category"})
    with pytest.warns(UserWarning, match="2 team.*GK count"):
        diagnosis = validate_keeper_count(frames)
    assert diagnosis.over == {("7", "away"): 3}
    assert diagnosis.none == (("7", "home"),)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert validate_keeper_count(frames, warn=False) == diagnosis
