"""TF-65 Task 4: soft plausibility guard, and the mark of what it removes (``kinematics_removed``)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.preprocess import PreprocessConfig, derive_velocities, smooth_frames
from silly_kicks.tracking.preprocess._guard import PlausibilityWarning, apply_plausibility_guard

_TOKENS = ("speed", "acceleration", "speed_and_acceleration")


def _frames(speeds, accels=None, *, is_ball=False):
    speeds = np.asarray(speeds, dtype=np.float32)
    accels = np.zeros(len(speeds), dtype=np.float32) if accels is None else np.asarray(accels, dtype=np.float32)
    still = np.zeros(len(speeds), dtype=np.float32)
    return pd.DataFrame(
        {
            "is_ball": is_ball,
            "vx": speeds,
            "vy": still,
            "speed": np.abs(speeds),
            "accel_x": accels,
            "accel_y": still,
            "accel": np.abs(accels),
        }
    )


def test_guard_nans_implausible_soft_with_warning_not_raise():
    f = _frames([5.0, 500.0, 10.0])
    cfg = PreprocessConfig.default()
    with pytest.warns(PlausibilityWarning):
        out = apply_plausibility_guard(f, cfg)
    assert pd.isna(out.loc[1, "speed"]) and pd.isna(out.loc[1, "vx"])
    assert out.loc[0, "speed"] == 5.0 and out.loc[2, "speed"] == 10.0  # plausible untouched


def test_guard_does_not_raise_on_out_of_pitch_ball():
    f = _frames(np.full(100, 60.0), is_ball=True)  # ~6% out-of-pitch ball analogue, all > 40
    cfg = PreprocessConfig.default()
    with pytest.warns(PlausibilityWarning):
        out = apply_plausibility_guard(f, cfg)  # must return, not raise
    assert out["speed"].isna().all()


@pytest.mark.parametrize(
    ("is_ball", "speed", "accel", "token"),
    [
        (True, 20.0, 50.0, None),  # a kicked ball: the bound of the acceleration is one for a player
        (True, 60.0, 50.0, "speed"),
        (False, 5.0, 50.0, "acceleration"),
        (False, 60.0, 5.0, "speed"),
        (False, 60.0, 50.0, "speed_and_acceleration"),
        (False, 40.0, 10.0, None),  # a value at a bound stays
        (True, 40.0, 10.0, None),
    ],
)
def test_the_mark_says_what_was_removed(is_ball, speed, accel, token):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PlausibilityWarning)
        row = apply_plausibility_guard(_frames([speed], [accel], is_ball=is_ball)).iloc[0]
    assert (None if pd.isna(row["kinematics_removed"]) else row["kinematics_removed"]) == token
    no_speed, no_accel = token in ("speed", "speed_and_acceleration"), token in _TOKENS[1:]
    assert row[["vx", "vy", "speed"]].isna().tolist() == [no_speed] * 3
    assert row[["accel_x", "accel_y", "accel"]].isna().tolist() == [no_accel] * 3
    assert no_speed or row["speed"] == speed
    assert no_accel or row["accel"] == accel


def test_the_warning_names_the_sums_of_the_column():
    players = _frames([60.0, 60.0, 60.0, 5.0, 5.0], [50.0, 5.0, 5.0, 50.0, 5.0])
    ball = _frames([60.0, 20.0], [50.0, 50.0], is_ball=True)
    with pytest.warns(PlausibilityWarning) as caught:
        out = apply_plausibility_guard(pd.concat([players, ball], ignore_index=True))
    counts = out["kinematics_removed"].value_counts()
    assert counts.to_dict() == {"speed": 3, "acceleration": 1, "speed_and_acceleration": 1}
    text = str(caught[0].message)
    assert "4 frame(s) with speed > 40.0 m/s" in text
    assert "2 player frame(s) with |accel| > 10.0 m/s^2" in text


def test_derive_velocities_gives_the_mark_on_each_table():
    """One player runs at 50 m/s and one walks. The ball is hit from rest: its acceleration stays, with no mark."""
    n, hz = 60, 25.0
    frame = np.arange(n)
    x = {"p1": 0.25 * frame / 8, "p2": 2.0 * frame, None: np.where(frame < 30, 20.0, 20.0 + (frame - 30) * 1.0)}
    f = pd.concat(
        [
            pd.DataFrame(
                {
                    "game_id": 1,
                    "period_id": 1,
                    "frame_id": frame,
                    "time_seconds": frame / hz,
                    "frame_rate": hz,
                    "player_id": player,
                    "is_ball": player is None,
                    "x": place,
                    "y": 30.0,
                }
            )
            for player, place in x.items()
        ],
        ignore_index=True,
    )
    smoothed = smooth_frames(f)
    with pytest.warns(PlausibilityWarning):
        out = derive_velocities(smoothed)
    assert (out.loc[out["player_id"] == "p2", "kinematics_removed"] == "speed").all()
    assert out.loc[out["player_id"] != "p2", "kinematics_removed"].isna().all()
    ball = out[out["is_ball"]]
    assert ball["accel"].notna().all() and ball["accel"].max() > 100.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", PlausibilityWarning)
        calm = derive_velocities(smoothed[smoothed["player_id"] == "p1"])
    for table in (out, calm):  # the closed domain stands also in a table with no removed value
        assert tuple(table["kinematics_removed"].cat.categories) == _TOKENS
    assert calm["kinematics_removed"].isna().all()
