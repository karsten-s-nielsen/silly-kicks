"""ADR-141: `play_left_to_right` with a row that has no `period_id`.

A row with no period is in no period: it adds no period to the set to flip, and no period's flip reaches it. A player
row with no period is oriented by its own label; a ball row with no period keeps its coordinates and is counted.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from silly_kicks.tracking import OrientationUnresolvedWarning
from silly_kicks.tracking.utils import play_left_to_right

_COUNT = r"^play_left_to_right's flip: 1 ball row\(s\) have no period_id, so they are left out\.$"


def _row(period_id, player_id, team_id, x, y, *, is_ball=False, td: str | None = "rtl"):
    return {
        "game_id": 1,
        "period_id": period_id,
        "frame_id": 0,
        "time_seconds": 0.0,
        "frame_rate": 25.0,
        "player_id": player_id,
        "team_id": team_id,
        "is_ball": is_ball,
        "is_goalkeeper": False,
        "x": x,
        "y": y,
        "z": float("nan"),
        "speed": 0.0,
        "speed_source": "native",
        "ball_state": "alive",
        "team_attacking_direction": td,
        "confidence": None,
        "visibility": None,
        "source_provider": "gradientsports",
    }


def _flip(frames: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OrientationUnresolvedWarning)
        return play_left_to_right(frames, home_team_id=100)


def _xy(out: pd.DataFrame, i: int) -> tuple[float, float]:
    return float(out["x"].iloc[i]), float(out["y"].iloc[i])


def test_a_home_row_with_no_period_flips_itself_and_no_other_row():
    frames = pd.DataFrame(
        [
            _row(1, 7, 100, 30.0, 20.0, td="ltr"),  # period 1 is already normalized
            _row(None, 8, 100, 30.0, 20.0, td="rtl"),  # R: a home row with no period that says "rtl"
            _row(None, None, None, 20.0, 34.0, is_ball=True, td=None),  # a ball row with no period
            _row(None, 9, 200, 40.0, 10.0, td="rtl"),  # an away row with no period, already normalized
        ]
    )
    out = _flip(frames)
    assert _xy(out, 0) == (30.0, 20.0)
    assert _xy(out, 1) == (75.0, 48.0)
    assert out["team_attacking_direction"].iloc[1] == "ltr"
    assert _xy(out, 2) == (20.0, 34.0)
    assert _xy(out, 3) == (40.0, 10.0)
    assert out["team_attacking_direction"].iloc[3] == "rtl"


def test_an_away_row_with_no_period_is_oriented_by_its_own_label():
    frames = pd.DataFrame(
        [
            _row(1, 7, 100, 30.0, 20.0, td="ltr"),
            _row(None, 9, 200, 40.0, 10.0, td="ltr"),  # an away row with no period that says "ltr": it flips
        ]
    )
    out = _flip(frames)
    assert _xy(out, 0) == (30.0, 20.0)
    assert _xy(out, 1) == (65.0, 58.0)
    assert out["team_attacking_direction"].iloc[1] == "rtl"


def test_a_ball_row_with_no_period_keeps_its_coordinates_and_is_counted():
    frames = pd.DataFrame(
        [
            _row(1, 7, 100, 30.0, 20.0, td="rtl"),
            _row(1, None, None, 40.0, 50.0, is_ball=True, td=None),
            _row(None, None, None, 20.0, 34.0, is_ball=True, td=None),
        ]
    )
    with pytest.warns(OrientationUnresolvedWarning, match=_COUNT):
        out = play_left_to_right(frames, home_team_id=100)
    assert _xy(out, 0) == (75.0, 48.0)
    assert _xy(out, 1) == (65.0, 18.0)
    assert _xy(out, 2) == (20.0, 34.0)


def test_a_complete_input_flips_by_period_and_counts_nothing():
    frames = pd.DataFrame(
        [
            _row(1, 7, 100, 30.0, 20.0, td="rtl"),
            _row(1, None, None, 40.0, 50.0, is_ball=True, td=None),
            _row(2, 7, 100, 30.0, 20.0, td="ltr"),
            _row(2, None, None, 40.0, 50.0, is_ball=True, td=None),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", OrientationUnresolvedWarning)
        out = play_left_to_right(frames, home_team_id=100)
    assert [_xy(out, i) for i in range(4)] == [(75.0, 48.0), (65.0, 18.0), (30.0, 20.0), (40.0, 50.0)]
