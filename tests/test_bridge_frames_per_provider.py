"""The bridge frames of each provider's committed match with a false ``on_pitch`` mark (ADR-148).

The Gradient Sports match holds each sample for 2 frames, as its feed does; the DFL and SkillCorner matches hold none.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from silly_kicks import bridge
from silly_kicks.id_compat import canonical_id_series
from tests import _typed_matches as T

_PROVIDERS = ("dfl", "gradientsports", "skillcorner")
_HOLD = {"dfl": 1, "gradientsports": 2, "skillcorner": 1}
_RATE = {"dfl": 25.0, "gradientsports": 29.97, "skillcorner": 10.0}


def _tracks(rows: pd.DataFrame, ball: np.ndarray) -> Iterator[tuple[bool, np.ndarray]]:
    """Each track (a player, or the ball, in one period) in frame order: (is the ball, its row positions)."""
    key = rows["player_id"].astype(object).where(~ball, "ball")
    order = np.lexsort([rows["frame_id"].to_numpy(), rows["period_id"].to_numpy()])
    for idx in pd.Series(order).groupby([rows["period_id"].to_numpy()[order], key.to_numpy()[order]]).agg(list):
        yield bool(ball[idx[0]]), np.asarray(idx, dtype=np.int64)


def _coords(rows: pd.DataFrame, is_ball: bool) -> tuple[str, ...]:
    """The coordinates that a held sample repeats: x, y and speed, and the ball's height."""
    return ("x", "y", "z", "speed") if is_ball else ("x", "y", "speed")


def _feed(rows: pd.DataFrame, idx: np.ndarray, is_ball: bool) -> tuple[np.ndarray, np.ndarray, int]:
    """The known rows, the feed rows and the hold count ``h`` of one track, read row by row."""
    values = {c: rows[c].to_numpy(dtype=np.float64)[idx] for c in _coords(rows, is_ball)}
    fids = rows["frame_id"].to_numpy(dtype=np.int64)[idx]
    known = np.isfinite(values["x"]) & np.isfinite(values["y"])
    run, runs = np.zeros(len(idx), dtype=np.int64), [1]
    for i in range(1, len(idx)):
        same = all(
            values[c][i] == values[c][i - 1] or (np.isnan(values[c][i]) and np.isnan(values[c][i - 1])) for c in values
        )
        if known[i] and known[i - 1] and fids[i] == fids[i - 1] + 1 and same:
            run[i] = run[i - 1]
            runs[-1] += 1
        else:
            run[i] = run[i - 1] + 1
            runs.append(1)
    lengths = [runs[r] for r in sorted(set(run[known]))]
    if not lengths:
        return known, known.copy(), 1
    counts = pd.Series(lengths).value_counts()
    h = int(min(counts.index[counts == counts.max()]))
    starts = np.concatenate([[0], np.flatnonzero(np.diff(run)) + 1])  # the first row of each run
    place = np.arange(len(idx)) - starts[run]
    return known, known & (place % h == 0), h


def _hold_counts(rows: pd.DataFrame, ball: np.ndarray) -> list[int]:
    return [_feed(rows, idx, is_ball)[2] for is_ball, idx in _tracks(rows, ball)]


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_the_hold_count_of_each_provider(provider):
    rows = T.typed_match_with_false_mark(provider)["tracking"].to_pandas()
    counts = _hold_counts(rows, rows["player_id"].eq("ball").to_numpy(dtype=bool))
    assert counts and set(counts) == {_HOLD[provider]}


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_the_bridge_frames_hold_no_held_sample(provider, monkeypatch):
    filled = bridge.to_frames(T.typed_match_with_false_mark(provider))
    assert set(_hold_counts(filled, filled["is_ball"].to_numpy(dtype=bool))) == {1}
    monkeypatch.setattr(bridge, "_fill_held", lambda frames: frames)
    copied = bridge.to_frames(T.typed_match_with_false_mark(provider))
    moved = ~np.isclose(filled[["x", "y", "z"]], copied[["x", "y", "z"]], equal_nan=True).all(axis=1)
    if _HOLD[provider] == 1:
        assert not moved.any()  # the other side: a feed that holds no sample changes 0 rows
        return
    assert moved.any()  # non-vacuity: the fill moves rows
    for is_ball, idx in _tracks(copied, copied["is_ball"].to_numpy(dtype=bool)):
        known, feed, _ = _feed(copied, idx, is_ball)
        fids = copied["frame_id"].to_numpy(dtype=np.int64)[idx]
        feeds = np.flatnonzero(feed)
        for i in (int(k) for k in np.flatnonzero(known & ~feed)):
            before, after = feeds[feeds < i], feeds[feeds > i]
            line = bool(len(before) and len(after))
            p, r = (int(before[-1]), int(after[0])) if line else (i, i)
            line = line and bool(known[p : r + 1].all()) and int(fids[r] - fids[p]) == r - p
            for c in ("x", "y", "z") if is_ball else ("x", "y"):
                v = copied[c].to_numpy(dtype=np.float64)[idx]
                expected = float(v[i])  # a held sample whose line does not exist keeps its copy
                if line and np.isfinite(v[p]) and np.isfinite(v[r]):
                    expected = float(v[p] + (v[r] - v[p]) * (fids[i] - fids[p]) / (fids[r] - fids[p]))
                got = float(filled[c].to_numpy(dtype=np.float64)[idx[i]])
                assert (np.isnan(expected) and np.isnan(got)) or abs(got - expected) <= 1e-4, (c, int(idx[i]))


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_each_frame_holds_one_ball_row(provider):
    frames = bridge.to_frames(T.typed_match_with_false_mark(provider))
    balls = frames.groupby(["period_id", "frame_id"])["is_ball"].sum()
    assert len(balls) and (balls == 1).all()


def _with_absent(provider: str) -> Mapping[str, pa.Table]:
    """The provider's input with ``tracking_absent`` rows: its own, or on Gradient Sports, whose match holds none, the
    rows of one player in three frames moved from ``tracking`` to ``tracking_absent`` (in memory)."""
    tables = T.typed_match_with_false_mark(provider)
    if tables["tracking_absent"].num_rows:
        return tables
    track = tables["tracking"].to_pandas()
    player = track.loc[track["player_id"].ne("ball"), "player_id"].iloc[0]
    his = np.flatnonzero(track["player_id"].eq(player).to_numpy())[:3]
    built = dict(tables)
    built["tracking"] = tables["tracking"].take(np.setdiff1d(np.arange(len(track)), his))
    absent = tables["tracking_absent"].schema
    built["tracking_absent"] = pa.Table.from_pandas(track.iloc[his][absent.names], schema=absent, preserve_index=False)
    return built


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_each_absent_player_has_a_row_with_no_position(provider):
    tables = _with_absent(provider)
    frames = bridge.to_frames(tables)
    track = tables["tracking"].to_pandas()
    players = track[track["player_id"].ne("ball")]
    with_records = set(zip(players["period_id"], players["frame_id"], strict=True))
    absent = tables["tracking_absent"].to_pandas()
    absent = absent[[(p, f) in with_records for p, f in zip(absent["period_id"], absent["frame_id"], strict=True)]]
    assert len(absent)  # non-vacuity: absent players in frames with player records
    rows = frames.assign(_player=canonical_id_series(frames["player_id"].astype(object)))
    keys = zip(absent["period_id"], absent["frame_id"], canonical_id_series(absent["player_id"]), strict=True)
    for period, frame, player in keys:
        his = rows[(rows["period_id"] == period) & (rows["frame_id"] == frame) & (rows["_player"] == player)]
        assert len(his) == 1, (period, frame, player)
        assert his[["x", "y"]].isna().all(axis=None), (period, frame, player)


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_the_frame_rate_of_each_provider(provider):
    frames = bridge.to_frames(T.typed_match_with_false_mark(provider))
    assert set(frames["frame_rate"].unique().tolist()) == {_RATE[provider]}
