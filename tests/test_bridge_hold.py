"""The fill of held samples at the bridge (``silly_kicks.bridge.to_frames``; ADR-148), on built tables.

A feed that holds each sample for ``h`` frames repeats it. The bridge puts a held sample on the line between the feed
sample that it copies and the next feed sample; where that line does not exist, the held sample keeps the provider's
value. Each built table here has one exact expected value per row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks import bridge
from silly_kicks.tracking._shot_goalmouth import _collapse_held_samples
from silly_kicks.tracking.preprocess._dedup import trajectory_dedup_mask
from tests import _typed_matches as T
from tests.test_bridge_frames import _ball, _player, _tables

NAN = np.nan


def _track(x, *, y=None, z=None, speed=None, frame_ids=None, ball=False, player="9") -> pd.DataFrame:
    """One track in period 1, with the columns that the fill reads."""
    n = len(x)
    return pd.DataFrame(
        {
            "period_id": 1,
            "frame_id": np.arange(1, n + 1) if frame_ids is None else np.asarray(frame_ids),
            "player_id": None if ball else player,
            "is_ball": ball,
            "x": np.asarray(x, dtype=np.float64),
            "y": np.full(n, 34.0) if y is None else np.asarray(y, dtype=np.float64),
            "z": np.full(n, NAN) if z is None else np.asarray(z, dtype=np.float64),
            "speed": np.full(n, NAN) if speed is None else np.asarray(speed, dtype=np.float64),
        }
    )


def _filled(*tracks: pd.DataFrame) -> pd.DataFrame:
    return bridge._fill_held(pd.concat(tracks, ignore_index=True))


def _column(frames: pd.DataFrame, column: str, *, ball: bool = False, player: str = "9") -> list:
    rows = frames["is_ball"] if ball else frames["player_id"].eq(player)
    return frames.loc[rows.to_numpy(dtype=bool), column].tolist()


def _same(got: list, expected: list) -> bool:
    """Equal row by row; a missing value equals only a missing value."""
    return len(got) == len(expected) and all(
        (pd.isna(g) and pd.isna(e)) or (not pd.isna(g) and g == e) for g, e in zip(got, expected, strict=True)
    )


def _held_frames(rows) -> pd.DataFrame:
    """``to_frames`` of built tables: ``rows`` is a list of (player or ``"ball"``, x, y, more) per frame 1, 2, ...;
    the positions are in the frames' metres (the tables hold them centred)."""
    tracking = []
    for frame, frame_rows in enumerate(rows, start=1):
        for who, x, y, more in frame_rows:
            cx = None if x is None else x - 52.5
            cy = None if y is None else y - 34.0
            row = _ball(cx, cy, frame=frame, **more) if who == "ball" else _player(who, cx, cy, frame=frame, **more)
            tracking.append(row)
    return bridge.to_frames(_tables(tracking))


def test_a_held_track_lies_on_the_line_between_its_feed_samples():
    player = _track(np.repeat([0.0, 2.0, 4.0, 6.0], 2), y=np.repeat([30.0, 32.0, 34.0, 36.0], 2))
    ball = _track(np.repeat([0.0, 1.0, 2.0, 3.0], 2), z=np.repeat([0.0, 0.5, 1.0, 1.5], 2), ball=True)
    f = _filled(player, ball)
    assert _column(f, "x") == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0]
    assert _column(f, "y") == [30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 36.0]
    assert _column(f, "x", ball=True) == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0]
    assert _column(f, "z", ball=True) == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.5]
    assert pd.isna(_column(f, "z")).all()  # a player has no height to fill


def test_a_track_whose_samples_are_not_held_is_not_changed():
    held = _track(np.repeat([0.0, 2.0, 4.0, 6.0], 2), player="9")
    free = _track([0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], player="10")  # one repeat: h = 1
    f = _filled(held, free)
    assert _column(f, "x", player="10") == [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert _column(f, "x", player="9") == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0]  # the held track beside it moves


def test_a_tie_of_the_run_lengths_is_no_hold():
    """Two runs of one sample and two runs of two: the smaller count is the hold count, so nothing is filled."""
    track = [10.0, 11.0, 11.0, 13.0, 15.0, 15.0]
    assert _same(_column(_filled(_track(track)), "x"), track)


def test_a_second_fill_changes_nothing():
    once = _filled(
        _track(np.repeat([0.0, 2.0, 5.0, 9.0], 2)),
        _track(np.repeat([1.0, 3.0, 2.0, 0.0], 2), z=np.repeat([0.0, 1.0, 0.5, 0.0], 2), ball=True),
    )
    assert _column(once, "x") == [0.0, 1.0, 2.0, 3.5, 5.0, 7.0, 9.0, 9.0]  # the first fill moved rows
    pd.testing.assert_frame_equal(bridge._fill_held(once), once)


def test_a_held_position_with_a_new_speed_keeps_the_provider_values():
    # row 4 repeats the position of row 3 with a new speed: it is no repeat, so it is a feed sample
    f = _filled(_track([0.0, 0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0], speed=[1.0, 1.0, 2.0, 2.5, 3.0, 3.0, 4.0, 4.0]))
    assert _column(f, "x") == [0.0, 1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 6.0]
    assert _column(f, "speed") == [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.0]


def test_a_held_speed_lies_on_the_line_between_its_feed_speeds():
    xs, speeds = np.repeat([10.0, 12.0, 14.0, 16.0], 2), np.repeat([1.0, 2.0, 3.0, 4.0], 2)
    frames = _held_frames([[("9", x, 30.0, {"speed": s})] for x, s in zip(xs, speeds, strict=True)])
    assert _column(frames, "x") == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 16.0]
    assert _column(frames, "speed") == [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.0]
    assert _column(frames, "speed_source") == ["native"] * 8  # as to_frames writes it: each row has a speed


def test_a_copy_of_a_missing_value_stays_missing():
    xs = np.repeat([10.0, 12.0, 14.0, 16.0], 2)
    zs = [0.0, 0.0, None, None, 1.0, 1.0, 1.5, 1.5]
    speeds = [1.0, 1.0, None, None, 3.0, 3.0, 4.0, 4.0]
    frames = _held_frames(
        [
            [("9", x, 30.0, {} if s is None else {"speed": s}), ("ball", x, 34.0, {"z": z})]
            for x, z, s in zip(xs, zs, speeds, strict=True)
        ]
    )
    # row 4 copies row 3, which has no height and no speed: its position is filled, its height and speed stay missing
    assert _column(frames, "x", ball=True) == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 16.0]
    assert _same(_column(frames, "z", ball=True), [0.0, 0.0, NAN, NAN, 1.0, 1.25, 1.5, 1.5])
    assert _same(_column(frames, "speed"), [1.0, 1.0, NAN, NAN, 3.0, 3.5, 4.0, 4.0])
    assert _same(_column(frames, "speed_source"), ["native", "native", None, None, *["native"] * 4])


def test_a_copy_keeps_its_value_when_the_next_feed_sample_has_none():
    xs = np.repeat([10.0, 12.0, 14.0, 16.0], 2)
    zs = [0.0, 0.0, 0.5, 0.5, None, None, 1.5, 1.5]
    speeds = [1.0, 1.0, 2.0, 2.0, None, None, 4.0, 4.0]
    frames = _held_frames(
        [
            [("9", x, 30.0, {} if s is None else {"speed": s}), ("ball", x, 34.0, {"z": z})]
            for x, z, s in zip(xs, zs, speeds, strict=True)
        ]
    )
    # rows 2 and 4: the next feed sample (rows 3 and 5) has the value on row 2 and none on row 4
    assert _column(frames, "x") == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 16.0]
    assert _same(_column(frames, "z", ball=True), [0.0, 0.25, 0.5, 0.5, NAN, NAN, 1.5, 1.5])
    assert _same(_column(frames, "speed"), [1.0, 1.5, 2.0, 2.0, NAN, NAN, 4.0, 4.0])


def test_a_copy_before_a_row_with_no_position_keeps_its_value():
    x = [0.0, 0.0, NAN, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0]
    z = [0.0, 0.0, NAN, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5]
    speed = [1.0, 1.0, NAN, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
    f = _filled(_track(x, y=[NAN if np.isnan(v) else 34.0 for v in x], z=z, speed=speed, ball=True))
    # row 2 lies before the row with no position (row 3): it keeps its x, y, z and speed; row 5 and row 7 are filled
    assert _same(_column(f, "x", ball=True), [0.0, 0.0, NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0])
    assert _same(_column(f, "y", ball=True), [34.0, 34.0, NAN, *[34.0] * 6])
    assert _same(_column(f, "z", ball=True), [0.0, 0.0, NAN, 0.5, 0.75, 1.0, 1.25, 1.5, 1.5])
    assert _same(_column(f, "speed", ball=True), [1.0, 1.0, NAN, 2.0, 2.5, 3.0, 3.5, 4.0, 4.0])


def test_a_copy_before_a_gap_of_frames_keeps_its_value():
    frame_ids = [1, 2, 4, 5, 6, 7]  # frame 3 is not in the track
    f = _filled(
        _track([0.0, 0.0, 2.0, 2.0, 4.0, 4.0], z=[0.0, 0.0, 0.5, 0.5, 1.0, 1.0], frame_ids=frame_ids, ball=True)
    )
    # row 2 lies before the gap: it keeps its values; row 4 (frames 4 to 6 follow) is filled
    assert _column(f, "x", ball=True) == [0.0, 0.0, 2.0, 3.0, 4.0, 4.0]
    assert _column(f, "z", ball=True) == [0.0, 0.0, 0.5, 0.75, 1.0, 1.0]


def test_a_copy_after_the_last_feed_sample_keeps_its_value():
    f = _filled(
        _track(
            [0.0, 0.0, 2.0, 2.0, 4.0, 4.0],
            y=[30.0, 30.0, 32.0, 32.0, 34.0, 34.0],
            z=[0.0, 0.0, 0.5, 0.5, 1.0, 1.0],
            speed=[1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            ball=True,
        )
    )
    assert _column(f, "x", ball=True) == [0.0, 1.0, 2.0, 3.0, 4.0, 4.0]
    assert _column(f, "y", ball=True) == [30.0, 31.0, 32.0, 33.0, 34.0, 34.0]
    assert _column(f, "z", ball=True) == [0.0, 0.25, 0.5, 0.75, 1.0, 1.0]
    assert _column(f, "speed", ball=True) == [1.0, 1.5, 2.0, 2.5, 3.0, 3.0]
    # a track that ends in a row with no position, which has a height and a speed: no feed sample follows row 4
    f = _filled(
        _track(
            [0.0, 0.0, 2.0, 2.0, NAN],
            y=[34.0, 34.0, 34.0, 34.0, NAN],
            z=[0.0, 0.0, 0.5, 0.5, 0.9],
            speed=[1.0, 1.0, 2.0, 2.0, 5.0],
            ball=True,
        )
    )
    assert _same(_column(f, "x", ball=True), [0.0, 1.0, 2.0, 2.0, NAN])
    assert _column(f, "z", ball=True) == [0.0, 0.25, 0.5, 0.5, 0.9]
    assert _column(f, "speed", ball=True) == [1.0, 1.5, 2.0, 2.0, 5.0]


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner"])
def test_the_committed_matches_are_not_changed(provider, monkeypatch):
    filled = bridge.to_frames(T.tables(provider))
    monkeypatch.setattr(bridge, "_fill_held", lambda frames: frames)
    pd.testing.assert_frame_equal(filled, bridge.to_frames(T.tables(provider)))


def _kept(t: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> list[bool]:
    return np.isin(t, _collapse_held_samples(t, x, y, z)[0]).tolist()


def test_one_definition_gives_the_released_masks():
    t = np.arange(3.0)
    # x and y repeat, z differs: the flat mask drops the repeat, the mask in three dimensions keeps it
    x, y, z = np.array([0.0, 0.0, 1.0]), np.zeros(3), np.array([0.0, 0.5, 0.5])
    assert trajectory_dedup_mask(x, y).tolist() == [True, False, True]
    assert _kept(t, x, y, z) == [True, True, True]
    # a missing height in both samples is a repeat in three dimensions
    z = np.array([NAN, NAN, 0.0])
    assert trajectory_dedup_mask(x, y).tolist() == [True, False, True]
    assert _kept(t, x, y, z) == [True, False, True]
    # a sample with no position repeats nothing
    x = np.array([0.0, NAN, NAN])
    assert trajectory_dedup_mask(x, y).tolist() == [True, True, True]
    assert _kept(t, x, y, np.zeros(3)) == [True, True, True]
    # the other side: a track with no repeat
    x = np.array([0.0, 1.0, 2.0])
    assert trajectory_dedup_mask(x, y).tolist() == [True, True, True]
    assert _kept(t, x, y, np.zeros(3)) == [True, True, True]
