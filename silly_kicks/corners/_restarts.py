"""The corners of a SkillCorner match from its restart markers, and the kick of each one from the ball (ADR-145).

The files of SkillCorner have no corner event. A corner is a marker on the possession before the stoppage
(``game_interruption_after``) or on the one after it (``game_interruption_before``). Neither says when the ball was
kicked, so the kick is read from the ball: the last frame of a rest at the corner flag that a release follows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import float_values
from silly_kicks.id_compat import canonical_id, canonical_id_series
from silly_kicks.spadl import config as spadlconfig

_LENGTH, _WIDTH = float(spadlconfig.field_length), float(spadlconfig.field_width)
_MARKS = ("corner_for", "corner_against")

#: The limits of a kick (ADR-145). "The pilot" is the maintainer's corner study of 2026-11, not in this repository.
_REST_S = 0.5  # the shortest rest. The sample: a broadcast often shows the ball for less than 1 s before the kick
_REST_M = 1.0  # from the first point of the rest. The pilot's middle candidate: the track of a still ball shakes
_RELEASE_S, _RELEASE_M = 1.5, 3.0  # after the rest the ball is more than 3 m away within 1.5 s. The pilot
_FLAG_M = 3.0  # from the first point of the rest to the corner flag. The pilot
_TO_POSSESSION_S = 10.0  # from the kick to the first possession, with no other restart between. The pilot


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


def corners_from_events(events: pd.DataFrame, frames: pd.DataFrame, *, short_m: float) -> pd.DataFrame:
    """One row for each corner marker of one match, with the columns of the identification table but ``corner_id``.

    A marker after one possession and the marker before the next one are one corner. A marker at the end of a period is
    none: the period ended before the kick. A corner whose kick the ball does not show has no time, place or side.
    """
    p = events[events["event_type"] == "player_possession"]
    p = p.assign(**{c: float_values(p[c]) for c in ("period", "frame_start", "frame_end")})
    p = p.dropna(subset=["player_id", "frame_start", "frame_end"])
    p = p.sort_values("frame_start", kind="stable", ignore_index=True)
    last = p.shift().where(p["period"].eq(p["period"].shift()))  # the possession before, in the same period
    own = p["game_interruption_before"].isin(_MARKS)
    marker = p["game_interruption_before"].where(own, last["game_interruption_after"])
    team = canonical_id_series(p["team_id"]).where(own, canonical_id_series(last["team_id"]))

    # The frame numbers of a match run on across its periods, so one sorted array finds each gap.
    ball = frames[_flag(frames["is_ball"]).to_numpy()].sort_values("frame_id", kind="stable")
    gap_start = last["frame_end"].fillna(p["period"].map(ball.groupby("period_id")["frame_id"].min()))
    seen = ball[_flag(ball["visibility"]).to_numpy() & ball["x"].notna().to_numpy()]
    track = seen[["time_seconds", "x", "y"]].to_numpy(dtype=float)
    ids = float_values(seen["frame_id"])
    lo, hi = np.searchsorted(ids, gap_start), np.searchsorted(ids, p["frame_start"], side="right")
    rate = float(frames["frame_rate"].iloc[0])
    corner = marker.isin(_MARKS).to_numpy()
    received = ball.set_index("frame_id")[["time_seconds", "x", "y"]].reindex(p["frame_start"]).to_numpy(dtype=float).T
    gaps = zip(lo[corner], hi[corner], received[0][corner], own[corner], strict=True)
    kicks = [_kick(track[a:b], rate, r, own_gap=o) for a, b, r, o in gaps]
    t_kick, x, y = np.array(kicks, dtype=float).reshape(-1, 3).T
    far = x < _LENGTH / 2  # the corner's team attacks toward the flag of the kick
    y = np.where(far, _WIDTH - y, y)

    teams = {canonical_id(t): t for t in frames["team_id"].dropna().unique()}
    other = dict(zip(teams, reversed(teams), strict=True)) if len(teams) == 2 else {}
    its_own = marker.isin(["corner_for"])
    taker = team.where(its_own, team.map(other))[corner]
    short = (own & its_own).to_numpy() & (_to_flag(*received[1:]) < short_m)
    return pd.DataFrame(
        {
            "game_id": frames["game_id"].iloc[0],
            "period_id": p["period"].to_numpy()[corner],
            "t_kick": t_kick,
            # each id as the frames spell it: Series.map makes 1 into 1.0 when one corner has no team
            "attacking_team_id": np.array([teams.get(t, np.nan) for t in taker], dtype=object),
            "corner_side": np.where(np.isnan(y), None, np.where(y >= _WIDTH / 2, "left", "right")),
            "kick_x": np.where(far, _LENGTH - x, x),
            "kick_y": y,
            "corner_kind": np.where(short[corner], "short", "direct"),
            "corner_source": "skillcorner_restart_marker",
        }
    )
