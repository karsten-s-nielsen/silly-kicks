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

#: A rest: the ball stays within 0.5 m of one point for 0.5 s or more. A release: within 1 s after the rest the ball is
#: more than 2 m from that point. At the flag: the point is within 2 m of a corner flag.
_REST_S, _REST_M, _RELEASE_S, _RELEASE_M, _FLAG_M = 0.5, 0.5, 1.0, 2.0, 2.0


def _to_flag(x, y):
    """The distance of each point to the nearest corner flag."""
    return np.hypot(np.minimum(np.abs(x), np.abs(_LENGTH - x)), np.minimum(np.abs(y), np.abs(_WIDTH - y)))


def _rests(t: np.ndarray, x: np.ndarray, y: np.ndarray, rate: float) -> list[tuple[int, int]]:
    """The first and the last position of each rest that a release follows, in time order."""
    out: list[tuple[int, int]] = []
    need, step, s = max(2, round(_REST_S * rate)), 1.5 / rate, 0
    while s + need <= len(t):
        e = s
        while e + 1 < len(t) and t[e + 1] - t[e] <= step and np.hypot(x[e + 1] - x[s], y[e + 1] - y[s]) < _REST_M:
            e += 1
        if e - s + 1 < need:
            s += 1
            continue
        after = slice(e + 1, int(np.searchsorted(t, t[e] + _RELEASE_S, side="right")))
        if (np.hypot(x[after] - x[s], y[after] - y[s]) > _RELEASE_M).any():
            out.append((s, e))
        s = e + 1
    return out


def _kick(ball: np.ndarray, rate: float, *, own_gap: bool) -> tuple[float, float, float]:
    """The time and the place of the corner kick in ``ball`` (time, x, y of each detected ball of one gap), or NaN.

    ``own_gap``: the corner is the only restart of the gap, so its rest is the last one at a flag. Otherwise another
    restart follows in the same gap. The corner then has the first rest of the gap, and a second rest must follow.
    """
    t, x, y = ball.T
    rests = _rests(t, x, y, rate)
    at_flag = [(s, e) for s, e in rests if _to_flag(x[s], y[s]) <= _FLAG_M]
    if not at_flag or not (own_gap or (len(rests) > 1 and at_flag[0] == rests[0])):
        return np.nan, np.nan, np.nan
    s, e = at_flag[-1] if own_gap else at_flag[0]
    return float(t[e]), float(x[s]), float(y[s])


def corners_from_events(events: pd.DataFrame, frames: pd.DataFrame, *, short_m: float) -> pd.DataFrame:
    """One row for each corner marker of one match, with the columns of the identification table but ``corner_id``.

    A marker after one possession and the marker before the next one are one corner. A marker at the end of a period is
    none: the period ended before the kick. A corner whose kick the ball does not show has no time, place or side.
    """
    p = events[events["event_type"] == "player_possession"]
    p = p.assign(**{c: float_values(p[c]) for c in ("period", "frame_start", "frame_end")})
    p = p.dropna(subset=["player_id", "frame_start", "frame_end"]).sort_values("frame_start", kind="stable")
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
    kicks = [_kick(track[a:b], rate, own_gap=o) for a, b, o in zip(lo[corner], hi[corner], own[corner], strict=True)]
    t_kick, x, y = np.array(kicks, dtype=float).reshape(-1, 3).T
    far = x < _LENGTH / 2  # the corner's team attacks toward the flag of the kick
    y = np.where(far, _WIDTH - y, y)

    teams = {canonical_id(t): t for t in frames["team_id"].dropna().unique()}
    other = dict(zip(teams, reversed(teams), strict=True)) if len(teams) == 2 else {}
    its_own = marker.isin(["corner_for"])
    taker = team.where(its_own, team.map(other))
    received = ball.set_index("frame_id")[["x", "y"]].reindex(p["frame_start"]).to_numpy(dtype=float).T
    short = (own & its_own).to_numpy() & (_to_flag(*received) < short_m)
    return pd.DataFrame(
        {
            "game_id": frames["game_id"].iloc[0],
            "period_id": p["period"].to_numpy()[corner],
            "t_kick": t_kick,
            "attacking_team_id": taker.map(teams).to_numpy()[corner],
            "corner_side": np.where(np.isnan(y), None, np.where(y >= _WIDTH / 2, "left", "right")),
            "kick_x": np.where(far, _LENGTH - x, x),
            "kick_y": y,
            "corner_kind": np.where(short[corner], "short", "direct"),
            "corner_source": "skillcorner_gi",
        }
    )
