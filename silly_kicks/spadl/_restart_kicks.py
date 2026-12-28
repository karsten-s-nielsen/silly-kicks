"""The kick of a SkillCorner restart, read from the ball (ADR-145, ADR-146).

The files of SkillCorner have no restart event, and no marker says when the ball was kicked. So the kick is read from
the detected ball between the possession before the restart and the one after it. The kick is the last frame of a rest
at the corner flag, or at the place of a free kick, that a release follows. The flight of the ball gives the kick of a
corner whose rest no detected frame shows. A throw-in starts when the ball crosses the touchline into the pitch. A goal
kick and a penalty get no time from the ball: on 32 matches with a coded time, no rule found enough of them within 1 s.

A corner, a free kick or a throw-in whose kick no detected ball shows is searched again, by the same rules, with the
provider's estimate of the ball too. SkillCorner codes no kick, so the accuracy of this search is not measured there. On
Gradient Sports the rule of a corner lies within 0.5 s of the coded kick on 74% of 125 corners, and within 1 s on 92%
(exploratory).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import float_values, whole_micros

from . import config as spadlconfig

_LENGTH, _WIDTH = float(spadlconfig.field_length), float(spadlconfig.field_width)
_CROSSED, _SHORT = spadlconfig.actiontype_id["corner_crossed"], spadlconfig.actiontype_id["corner_short"]
_FREE_KICKS = [spadlconfig.actiontype_id["freekick_crossed"], spadlconfig.actiontype_id["freekick_short"]]
_THROW_IN = spadlconfig.actiontype_id["throw_in"]
SHORT_RESTART_M = 15.0  # a corner or a free kick to a team-mate nearer than this is short

#: The limits of a kick (ADR-145). "The pilot" is the maintainer's corner study of 2026-11, not in this repository.
_REST_S = 0.5  # the shortest rest. The sample: a broadcast often shows the ball for less than 1 s before the kick
_REST_M = 1.0  # from the first point of the rest. The pilot's middle candidate: the track of a still ball shakes
_RELEASE_S, _RELEASE_M = 1.5, 3.0  # after the rest the ball is more than 3 m away within 1.5 s. The pilot
_FLAG_M = 3.0  # from the first point of the rest to the corner flag. The pilot
_TO_POSSESSION_S = 10.0  # from the kick to the first possession, with no other restart between. The pilot

#: The limits of a flight (ADR-146), from the same study; the first two were chosen on the 30 matches of the sample.
_FLIGHT_N, _FLIGHT_LOSS = 3, 9.0  # the frames of the fit, and the speed that the ball loses in each second (m/s)
_FLIGHT_V, _FLIGHT_LINE_M = 5.0, 1.0  # the least speed away from the flag; a frame's distance from the line of the path
_FLIGHT_ERROR_S, _FLIGHT_FAR_M = 0.3, 30.0  # the largest error of a kick; the first frame's distance from the flag
_FLAGS = np.array([[x, y] for x in (0.0, _LENGTH) for y in (0.0, _WIDTH)])

#: The limits of a free kick (ADR-146). They were judged on the coded time of 32 Gradient Sports matches.
_PLACE_M = 5.0  # from the first point of the rest to the place of the restart
_TO_TOUCH_S = 5.0  # from the kick to the first touch
#: The limits of a throw-in (ADR-146): the band of the touchline, outside and inside, and along the line from the place.
_BAND_OUT_M, _BAND_IN_M, _ALONG_M = 3.0, 1.5, 10.0


def _to_flag(x, y):
    """The distance of each point to the nearest corner flag."""
    return np.hypot(np.minimum(np.abs(x), np.abs(_LENGTH - x)), np.minimum(np.abs(y), np.abs(_WIDTH - y)))


def _to_centre(x, y):
    """The distance of each point to the centre spot."""
    return np.hypot(x - _LENGTH / 2, y - _WIDTH / 2)


def _release(t: np.ndarray, x: np.ndarray, y: np.ndarray, s: int, e: int) -> np.ndarray:
    """The positions of the ball that are a release from the rest ``s`` to ``e``."""
    after = np.arange(e + 1, np.searchsorted(t, t[e] + _RELEASE_S, side="right"))
    return after[np.hypot(x[after] - x[s], y[after] - y[s]) > _RELEASE_M]


def _rests(t: np.ndarray, x: np.ndarray, y: np.ndarray, rate: float) -> list[tuple[int, int]]:
    """The first and the last position of each rest that a release follows, in time order.

    A ball slower than about 2 m/s counts as at rest. So a ball that rolls before the strike keeps the rest going.
    """
    out: list[tuple[int, int]] = []
    need, step, s = max(2, round(_REST_S * rate)), 1.5 / rate, 0
    while s + need <= len(t):
        e = s
        while e + 1 < len(t) and t[e + 1] - t[e] <= step and np.hypot(x[e + 1] - x[s], y[e + 1] - y[s]) < _REST_M:
            e += 1
        if e - s + 1 < need:
            s += 1
            continue
        if len(_release(t, x, y, s, e)):
            out.append((s, e))
        s = e + 1
    return out


def _kick(ball: np.ndarray, rate: float, received: float, *, own_gap: bool) -> tuple[float, float, float]:
    """The time and the place of the corner kick in ``ball`` (time, x, y of each detected ball of one gap), or NaN.

    ``received``: the time of the first possession after the gap.

    ``own_gap``: the corner is the only restart of the gap, so its rest is the last one at a flag. Otherwise another
    restart follows in the same gap. The corner then has the first rest of the gap, and a second rest must follow.

    A rest is the kick only when the ball then goes toward the centre spot: a ball that rolls away behind the line
    waits for its kick. And in a gap with one restart, the ball is not at a flag again after it, and the possession
    starts at most 10 s later: if not, the possession follows a later kick, in frames with no detected ball.
    """
    t, x, y = ball.T
    rests = _rests(t, x, y, rate)
    at_flag = [(s, e) for s, e in rests if _to_flag(x[s], y[s]) <= _FLAG_M]
    if not at_flag or not (own_gap or (len(rests) > 1 and at_flag[0] == rests[0])):
        return np.nan, np.nan, np.nan
    s, e = at_flag[-1] if own_gap else at_flag[0]
    out, later = _release(t, x, y, s, e), t > t[e] + _RELEASE_S
    into_the_field = (_to_centre(x[out], y[out]) < _to_centre(x[s], y[s])).any()
    another_kick = received - t[e] > _TO_POSSESSION_S or (_to_flag(x[later], y[later]) <= _FLAG_M).any()
    if not into_the_field or (own_gap and another_kick):
        return np.nan, np.nan, np.nan
    return float(t[e]), float(x[s]), float(y[s])


def _flight(ball: np.ndarray, rate: float, received: float) -> tuple[float, float, float]:
    """The time of the kick and its flag from the flight of the ball, for a kick that no detected frame shows, or NaN.

    The first frames in a row that go straight away from a flag are the flight. The kick is where its line comes back
    to the corner arc. A ball loses speed, so it was faster there than in the frames of the fit.
    """
    none = np.nan, np.nan, np.nan
    for i in range(len(ball) - _FLIGHT_N + 1):
        t, xy = ball[i : i + _FLIGHT_N, 0], ball[i : i + _FLIGHT_N, 1:]
        if np.diff(t).max() > 1.5 / rate:
            continue  # the frames are not in a row
        mean = xy.mean(axis=0)
        u = np.linalg.svd(xy - mean)[2][0]  # the direction of the path
        off = (xy - mean) - np.outer((xy - mean) @ u, u)
        if np.hypot(*off.T).max() > _FLIGHT_LINE_M:
            continue
        for flag in _FLAGS:
            d, dt = np.hypot(*(xy - flag).T), t - t.mean()
            v = dt @ (d - d.mean()) / (dt @ dt)
            if np.hypot(*((flag - mean) - (flag - mean) @ u * u)) > _FLAG_M or v < _FLIGHT_V:
                continue
            way = d.mean() - 1.0  # from the corner arc, 1 m from the flag, to the middle of the fit
            back = (np.sqrt(v**2 + 2 * _FLIGHT_LOSS * way) - v) / _FLIGHT_LOSS
            noise = np.sqrt((((d - d.mean() - v * dt) ** 2).sum() + (off**2).sum()) / (2 * _FLIGHT_N - 4))
            spread = max(noise, 0.05) / v * np.sqrt(1 / _FLIGHT_N + way**2 / (v**2 * (dt @ dt)))
            kick = t.mean() - back
            bad = np.hypot(spread, (way / v - back) / 2) > _FLIGHT_ERROR_S or d[0] > _FLIGHT_FAR_M or kick > received
            return none if bad else (float(kick), float(flag[0]), float(flag[1]))
    return none


def _from_place(ball: np.ndarray, rate: float, received: float, x0: float, y0: float) -> float:
    """The time of a free kick in ``ball``: the end of the last rest at the place of the restart, or NaN.

    The place is in the direction of the team of the restart, and ``ball`` is not, so both directions count.
    """
    t, x, y = ball.T
    ends = [
        t[e]
        for s, e in _rests(t, x, y, rate)
        if np.hypot(x[s] - x0, y[s] - y0) <= _PLACE_M or np.hypot(_LENGTH - x[s] - x0, _WIDTH - y[s] - y0) <= _PLACE_M
    ]
    return float(ends[-1]) if ends and received - ends[-1] <= _TO_TOUCH_S else np.nan


def _over_the_line(ball: np.ndarray, start: float, received: float, x0: float, y0: float) -> float:
    """The time when the ball of a throw-in crosses the touchline into the pitch, or NaN. Each direction counts.

    The ball is in the band of the line and near the place of the throw-in. In the next 0.5 s it moves more than 3 m
    and at least 1 m into the pitch. The last such group of frames counts, from its first frame faster than 4 m/s. The
    kick is before the first touch, so the frame of the touch is in no group.
    """
    t, x, y = ball.T
    before_touch = whole_micros(t) < whole_micros(received)
    best = np.nan
    for px, py in ((x0, y0), (_LENGTH - x0, _WIDTH - y0)):
        for line in (0.0, _WIDTH) if np.isnan(py) else (0.0 if py < _WIDTH / 2 else _WIDTH,):
            d = y if line == 0.0 else _WIDTH - y
            band = (d >= -_BAND_OUT_M) & (d <= _BAND_IN_M) & (t >= start) & before_touch
            at = np.flatnonzero(band & ~(np.abs(x - px) > _ALONG_M))
            until = np.searchsorted(t, t[at] + 0.5, side="right")
            at = np.array(
                [i for i, k in zip(at.tolist(), until.tolist(), strict=True) if _comes_in(x, y, d, i, k)], dtype=int
            )
            if not len(at):
                continue
            group = at[np.flatnonzero(np.diff(t[at], prepend=-np.inf) > 0.3)[-1] :]
            after = np.minimum(group + 1, len(t) - 1)
            speed = np.hypot(x[after] - x[group], y[after] - y[group]) / np.maximum(t[after] - t[group], 1e-6)
            best = np.fmax(best, t[group[np.argmax(speed > 4.0)]])  # argmax: the first frame when none is so fast
    return float(best) if received - best <= _TO_TOUCH_S else np.nan


def _comes_in(x: np.ndarray, y: np.ndarray, d: np.ndarray, i: int, k: int) -> bool:
    """Does the ball at ``i`` move more than 3 m, and at least 1 m into the pitch, before ``k``?"""
    s = slice(i + 1, k)
    return bool(((np.hypot(x[s] - x[i], y[s] - y[i]) > 3.0) & (d[s] >= max(d[i], 0.0) + 1.0)).any())


def _search(out: pd.DataFrame, ask: np.ndarray, ball: pd.DataFrame, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """The time of the kick of each restart of ``out`` that ``ask`` marks, and the side of a corner, from the rows of
    ``ball``. NaN where they show no kick."""
    rows = np.column_stack([float_values(ball[c]) for c in ("period_id", "time_seconds", "x", "y")])
    rows = rows[~np.isnan(rows).any(axis=1)]  # a row with a missing value shows no ball (ADR-141)
    rows = rows[np.argsort(rows[:, 1], kind="stable")]
    tracks = {p: rows[rows[:, 0] == p, 1:] for p in np.unique(rows[:, 0])}

    own = out["time_source"].eq("reception").to_numpy()
    kick, side = np.full(len(out), np.nan), np.full(len(out), np.nan)
    free_kick, throw_in = out["type_id"].isin(_FREE_KICKS).to_numpy(), out["type_id"].eq(_THROW_IN).to_numpy()
    for i in np.flatnonzero(ask & out["period_id"].isin(list(tracks)).to_numpy()).tolist():
        track, (gap_start, touch) = tracks[out.at[i, "period_id"]], out.loc[i, ["gap_start", "touch"]].astype(float)
        at = whole_micros(track[:, 0])
        gap = track[(at >= whole_micros(gap_start)) & (at <= whole_micros(touch))]
        if throw_in[i]:
            near = track[(at >= whole_micros(gap_start)) & (at <= whole_micros(touch + 0.5))]
            kick[i] = _over_the_line(near, gap_start, touch, *out.loc[i, ["start_x", "start_y"]].astype(float))
            continue
        if free_kick[i]:
            kick[i] = _from_place(gap, rate, touch, *out.loc[i, ["start_x", "start_y"]].astype(float))
            continue
        t, x, y = _kick(gap, rate, touch, own_gap=bool(own[i]))
        if np.isnan(t) and own[i]:
            t, x, y = _flight(gap[gap[:, 0] >= touch - _TO_POSSESSION_S], rate, touch)
        if t >= gap_start:  # a flight can point back to a time before the gap
            # the team of the corner attacks toward the flag of its kick
            kick[i], side[i] = t, 0.0 if (y < _WIDTH / 2) == (x >= _LENGTH / 2) else _WIDTH
    return kick, side


def restart_kicks(restarts: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """``restarts`` (:func:`infer_restarts`) with the time of each kick that the ball shows.

    A kick of the detected ball has the mark ``"kick"``. A restart with no such kick is searched again on each ball row
    of ``frames``, and a kick found there has the mark ``"kick_estimated"``.

    ``frames``: the tracking frames of the same match, left to right or not. A corner also gets its side, which is the
    flag of its kick, and is short or crossed by the distance from that flag. Goal kicks and penalties stay as they
    are, and so does a free kick or a throw-in with no possession of its own.
    """
    if not len(restarts):
        return restarts
    ball, rate = frames[_flag(frames["is_ball"]).to_numpy()], float(frames["frame_rate"].iloc[0])
    out = restarts.reset_index(drop=True)
    own = out["time_source"].eq("reception").to_numpy()
    corner = out["type_id"].isin([_CROSSED, _SHORT]).to_numpy()
    ask = corner | (out["type_id"].isin([*_FREE_KICKS, _THROW_IN]).to_numpy() & own)
    kick, side = _search(out, ask, ball[_flag(ball["visibility"]).to_numpy()], rate)
    detected = ~np.isnan(kick)
    estimated_kick, estimated_side = _search(out, ask & ~detected, ball, rate)
    kick, side = np.where(detected, kick, estimated_kick), np.where(detected, side, estimated_side)
    seen = ~np.isnan(kick)
    passed = out["result_id"].eq(spadlconfig.result_id["success"]).to_numpy() & own
    near = np.asarray(np.hypot(out["end_x"] - out["start_x"], out["end_y"] - side)) < SHORT_RESTART_M
    out["time_seconds"] = np.where(seen, kick, out["time_seconds"])
    out["time_source"] = out["time_source"].where(~seen, "kick_estimated").where(~detected, "kick")
    # A restart with no time has only a place in the order: before the other restart of its gap, also when that one has
    # a kick. At the same time it stands first, because it is the first of the two rows.
    place = out.groupby(["period_id", "touch"])["time_seconds"].transform("min")
    out["time_seconds"] = out["time_seconds"].where(out["time_source"].notna(), place)
    seen &= corner
    out["start_y"] = np.where(seen, side, out["start_y"])
    out["end_y"] = np.where(seen & ~own, side, out["end_y"])
    out["type_id"] = np.where(seen, np.where(passed & near, _SHORT, _CROSSED), out["type_id"])
    return out
