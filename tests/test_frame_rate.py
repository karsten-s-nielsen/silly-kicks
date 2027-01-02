"""One reading of the frame rate: each function that needs it takes the first known rate of a period, else the middle
step of its times. Where neither is there, each keeps its own answer: a refusal by name, no window, or all frames with
a warning."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from silly_kicks._missing import frame_rate, frame_rates, frame_step
from silly_kicks.coordination import build_coordination_signals, period_windows, possession_windows_from_frames
from silly_kicks.corners import add_corner_gk
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._restart_kicks import restart_kicks
from silly_kicks.tracking import detect_ball_contacts, subsample_frames
from silly_kicks.tracking.preprocess import PreprocessConfig, derive_velocities, smooth_frames
from silly_kicks.tracking.schema import SPEED_SOURCE_UNAVAILABLE
from tests.coordination._fixtures import make_coordination_match
from tests.corners.test_keeper import corner_table, keeper_frames
from tests.spadl.test_restart_kicks import _frames as restart_frames
from tests.tracking.test_ball_contact import _synthetic_match_frames

pytestmark = pytest.mark.filterwarnings("ignore:vx/vy columns not found")


def _one_player() -> pd.DataFrame:
    """A curved path at 12.5 Hz: a smoother returns a straight line unchanged at any rate."""
    t = np.arange(60) / 12.5
    path = {"frame_id": range(60), "time_seconds": t, "x": 40 + np.sin(4 * t), "y": 30 + np.cos(4 * t)}
    row = {"game_id": "g1", "period_id": 1, "frame_rate": 12.5, "player_id": "p1", "is_ball": False}
    return pd.DataFrame({**path, **row})


def _match() -> pd.DataFrame:
    return make_coordination_match(seconds=90.0, hz=10.0, provider="sportec")


def _signals(frames: pd.DataFrame) -> pd.DataFrame:
    built = build_coordination_signals(frames, windows=period_windows(_match()))
    return pd.DataFrame({f"{team}{name}": v for (team, name), v in built.periods[0].team_signal.items()})


def _velocities(frames: pd.DataFrame) -> pd.DataFrame:
    config = PreprocessConfig.default()
    smoothed = smooth_frames(_one_player(), config=config)[["x_smoothed", "y_smoothed", "_preprocessed_with"]]
    return derive_velocities(frames.join(smoothed), config=config)


def _free_kick(frames: pd.DataFrame) -> pd.DataFrame:
    limits = {"period_id": 1, "time_seconds": 19.98, "time_source": "reception", "gap_start": 10.0, "touch": 20.0}
    place = {"start_x": 60.0, "start_y": 20.0, "end_x": 70.0, "end_y": 10.0, "result_id": 1}
    place["type_id"] = spadlconfig.actiontype_id["freekick_short"]
    return restart_kicks(pd.DataFrame([limits | place]), frames)


class _Reader(NamedTuple):
    read: Callable[[pd.DataFrame], pd.DataFrame]
    frames: Callable[[], pd.DataFrame]
    other_rate: float = 50.0  # a rate that gives another answer on these frames


_READERS = {
    "build_coordination_signals": _Reader(_signals, _match),
    "period_windows": _Reader(period_windows, _match),
    "possession_windows_from_frames": _Reader(possession_windows_from_frames, _match),
    "smooth_frames": _Reader(lambda f: smooth_frames(f, config=PreprocessConfig.default()), _one_player),
    "derive_velocities": _Reader(_velocities, _one_player),
    "subsample_frames": _Reader(lambda f: subsample_frames(f, 2.5), _one_player),
    "detect_ball_contacts": _Reader(detect_ball_contacts, _synthetic_match_frames, other_rate=2.0),
    "add_corner_gk": _Reader(
        lambda f: add_corner_gk(corner_table(), f), lambda: keeper_frames(hide={"gk": range(95, 105)})
    ),
    "restart_kicks": _Reader(_free_kick, lambda: restart_frames({(150, 180): (60.0, 20.0)})),
}


def _first_half_missing(frames: pd.DataFrame) -> pd.DataFrame:
    return frames.assign(frame_rate=frames["frame_rate"].where(np.arange(len(frames)) >= len(frames) // 2))


@pytest.mark.parametrize("name", _READERS)
@pytest.mark.parametrize(
    "without",
    [_first_half_missing, lambda f: f.assign(frame_rate=np.nan), lambda f: f.drop(columns="frame_rate")],
    ids=["first rows missing", "all missing", "no column"],
)
def test_each_reader_takes_the_rate_that_the_frames_give(name, without):
    reader, frames = _READERS[name], _READERS[name].frames()
    if name == "build_coordination_signals" and "frame_rate" not in without(frames):  # a required column there
        with pytest.raises(ValueError, match="missing required columns"):
            reader.read(without(frames))
        return
    want = reader.read(frames).drop(columns="frame_rate", errors="ignore")
    other = reader.read(frames.assign(frame_rate=reader.other_rate)).drop(columns="frame_rate", errors="ignore")
    assert not other.equals(want)  # non-vacuity: the answer reads the rate
    got = reader.read(without(frames)).drop(columns="frame_rate", errors="ignore")
    assert len(want)
    pd.testing.assert_frame_equal(got, want, rtol=1e-6)


@pytest.mark.parametrize("name", ["build_coordination_signals", "smooth_frames", "derive_velocities"])
def test_a_function_that_needs_the_rate_refuses_by_name_where_there_is_none(name):
    frames = _READERS[name].frames().assign(frame_rate=np.nan, time_seconds=1.0)
    with pytest.raises(ValueError, match=rf"{name}: the frames give no frame rate"):
        _READERS[name].read(frames)


@pytest.mark.parametrize("name", ["smooth_frames", "derive_velocities"])
def test_the_times_of_freeze_frames_give_no_rate(name):
    """They are the times of events, so the step between two of them is no step of a clock."""
    frames = _READERS[name].frames().assign(speed_source=SPEED_SOURCE_UNAVAILABLE)
    assert frame_rate(frames) == 12.5  # a rate that the source states is a rate
    frames["frame_rate"] = np.nan
    with pytest.raises(ValueError, match=rf"{name}: the frames give no frame rate"):
        _READERS[name].read(frames)
    with pytest.warns(UserWarning, match="subsample_frames: 1 of 1 periods"):
        assert subsample_frames(frames, 1.0) is frames


_TWO_GAMES = ["period_windows", "possession_windows_from_frames", "smooth_frames", "derive_velocities"]


@pytest.mark.parametrize("name", [*_TWO_GAMES, "subsample_frames", "detect_ball_contacts"])
def test_each_game_of_a_table_is_read_at_its_own_rate(name):
    reader, first = _READERS[name], _READERS[name].frames()
    game = first["game_id"].iloc[0]
    second = first.assign(game_id=f"{game}b" if isinstance(game, str) else game + 1, frame_rate=reader.other_rate)
    both = reader.read(pd.concat([first, second]))
    for frames in (first, second):
        own = both[both["game_id"] == frames["game_id"].iloc[0]].reset_index(drop=True)
        assert len(own)
        pd.testing.assert_frame_equal(own, reader.read(frames).reset_index(drop=True))


@pytest.mark.parametrize("without", [["game_id"], ["game_id", "frame_rate"]], ids=str)
@pytest.mark.parametrize("name", ["add_corner_gk", "restart_kicks", "subsample_frames", "detect_ball_contacts"])
def test_the_frames_of_one_game_need_no_game_id(name, without):
    reader, frames = _READERS[name], _READERS[name].frames()
    got, want = reader.read(frames.drop(columns=without)), reader.read(frames)
    assert len(want)
    pd.testing.assert_frame_equal(got, want[got.columns], rtol=1e-6)


@pytest.mark.parametrize(
    ("read", "column"), [(frame_rates, "period_id"), (_READERS["subsample_frames"].read, "frame_id")]
)
def test_a_table_with_no_period_or_no_frame_stops_by_the_name_of_the_column(read, column):
    with pytest.raises(KeyError, match=column):
        read(_one_player().drop(columns=["game_id", column]))


@pytest.mark.parametrize("name", [*_TWO_GAMES, "subsample_frames", "add_corner_gk", "restart_kicks"])
def test_a_period_with_two_rates_is_read_at_its_first(name):
    reader, frames = _READERS[name], _READERS[name].frames()
    two = frames.assign(frame_rate=np.where(np.arange(len(frames)) < 5, reader.other_rate, frames["frame_rate"]))
    got, want = (reader.read(f) for f in (two, frames.assign(frame_rate=reader.other_rate)))
    got, want = (table.drop(columns="frame_rate", errors="ignore") for table in (got, want))
    pd.testing.assert_frame_equal(got, want)


def _periods_of_each_kind() -> pd.DataFrame:
    """Two games of two rates, and a period of each kind that has its own answer, with its rows out of order."""
    t = np.arange(6.0)
    kinds = {
        ("g1", 1.0): {"frame_rate": 25.0, "time_seconds": t / 25},
        ("g2", 1.0): {"frame_rate": 10.0, "time_seconds": t / 10},
        ("g1", 2.0): {"frame_rate": np.nan, "time_seconds": t / 5},  # no known rate: its times give one
        ("g1", 3.0): {"frame_rate": [0.0, *[25.0] * 5], "time_seconds": t / 4},  # the first known rate is none
        ("g1", 4.0): {"frame_rate": [-1.0, *[25.0] * 5], "time_seconds": np.nan},
        ("g2", 2.0): {"frame_rate": np.nan, "time_seconds": [np.nan, *t[1:] / 8]},  # a row with no time
        ("g2", 3.0): {"frame_rate": np.nan, "time_seconds": t, "speed_source": SPEED_SOURCE_UNAVAILABLE},
        ("g2", 4.0): {"frame_rate": 2.0, "time_seconds": t, "speed_source": SPEED_SOURCE_UNAVAILABLE},
        (None, 1.0): {"frame_rate": np.nan, "time_seconds": t / 3},
        ("g1", np.nan): {"frame_rate": [np.nan, *[7.0] * 5], "time_seconds": t / 3},
    }
    parts = [
        pd.DataFrame({"speed_source": None, **k}, index=range(6)).assign(game_id=g, period_id=p)
        for (g, p), k in kinds.items()
    ]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=3)


def _rate_by_hand(rows: pd.DataFrame) -> float:
    """The rate of the rows of one period, with no code of the library."""
    known = [r for r in rows.get("frame_rate", pd.Series(dtype=float)) if r == r]
    times = sorted({t for t in rows.get("time_seconds", pd.Series(dtype=float)) if t == t})
    freeze = "speed_source" in rows and (rows["speed_source"] == SPEED_SOURCE_UNAVAILABLE).all()
    if known and known[0] > 0:
        return known[0]
    return np.nan if freeze or len(times) < 2 else 1.0 / np.median([b - a for a, b in pairwise(times)])


@pytest.mark.parametrize("without", [[], ["frame_rate"], ["time_seconds"], ["speed_source"]], ids=str)
def test_each_row_has_the_rate_of_its_period_alone(without):
    frames = _periods_of_each_kind().drop(columns=without)
    want = pd.Series(np.inf, index=frames.index)
    for _, rows in frames.groupby(["game_id", "period_id"], dropna=False):
        want[rows.index] = _rate_by_hand(rows)
        np.testing.assert_equal(frame_rate(rows), _rate_by_hand(rows))
    assert not np.isinf(want).any()
    np.testing.assert_array_equal(frame_rates(frames), want)
    assert len(frame_rates(frames.iloc[:0])) == 0


def test_the_coordination_signals_take_one_rate_for_a_call():
    frames = _match()
    two = frames.assign(frame_rate=np.where(np.arange(len(frames)) < 5, 25.0, frames["frame_rate"]))
    with pytest.raises(ValueError, match=r"frame_rate is not single-valued for the call"):
        _signals(two)


def test_a_period_with_no_rate_keeps_its_frames_and_says_so():
    frames = _one_player().assign(frame_rate=np.nan, time_seconds=np.nan)
    with pytest.warns(UserWarning, match="subsample_frames: 1 of 1 periods"):
        assert subsample_frames(frames, 1.0) is frames


def test_the_rate_of_a_table_with_no_rate_is_the_step_inside_one_period():
    first, second = np.arange(5) / 10, 0.03 + np.arange(5) / 10  # the two clocks do not meet
    frames = pd.DataFrame({"game_id": 1, "period_id": [1] * 5 + [2] * 5, "time_seconds": np.r_[first, second]})
    assert frame_rate(frames.sample(frac=1.0, random_state=0)) == pytest.approx(10.0)
    assert frame_rate(frames.iloc[4:]) == pytest.approx(10.0)  # a first period of one frame has no step
    later = frames.assign(frame_rate=[np.nan] * 5 + [25.0] * 5)
    assert frame_rate(later) == pytest.approx(10.0)  # the step of the first period goes before a later rate
    assert np.isnan(frame_rate(frames.iloc[:1])) and np.isnan(frame_rate(frames[["game_id", "period_id"]]))
    assert 1.0 / frame_step(np.array([np.nan, 25.0]), first) == 25.0
