"""The SkillCorner codes of the off-pitch mark (ADR-144): each player's spans, from the match file's own times.

A player is read from the frames, else from the clock, with a pair rule for a clock time that fits two periods.
``players.is_starter`` is not used: the files do not state it.

- A player with ``playing_time.by_period`` frames (``player_periods_skillcorner`` rows with both frames) is read from
  those frames. The player is on over the tracking frames ``[start_frame_id, end_frame_id]`` of each entry (over
  their union where two entries overlap) and off elsewhere. An edge whose frame lies within
  :data:`HALF_TIME_BAND_US` of its period's first or last frame time snaps to that frame. An ``end_frame_id`` past
  the last tracking frame (the tracking ends before the provider's match end) reads as that last frame. The code
  instants are the frames of each start and end. An instant within the band of a period's first or last frame time is
  a change at the break, and has no band (``Instant.banded`` false); every other instant has a band.
- A player with no such frames is read from the clock (``players_skillcorner.start_time`` and ``end_time``, the match
  clock). A start of 0 is on from the start of the data, with no code. No end time: on to the end of the data. A
  player with neither frames nor a start time has no codes: every row of the player is null. A clock
  time within :data:`HALF_TIME_BAND_US` of a period's last clock time, or of a later period's first clock time, is a
  change at the break: an end at the end of the earlier period, a start at the start of the next one, with no band.
  This test comes first: such a time is a change at the break even where it also lies inside another period's range.
  A clock time inside one period's clock range is an instant of that period. A clock time inside no range leaves the
  player with no codes (every row null).
- A clock time inside two periods' ranges has two readings: the earlier and the later period. The pair rule decides
  it. The exit code (an end time, with no start or a start of 0) and the entry code (a start time, with no end) of one
  substitution are paired when they have the same team and the same clock time, and each has exactly one partner. A
  reading is rejected when either player has a tracking row on its off side (the exit player at or after the
  instant, the entry player before it). When exactly one reading is left, both codes take it. Else each code keeps
  both instants: the player's rows between the two readings are not decided (null), and each reading has a band.
- A clock player whose codes are not in time order under the readings that the file allows (an end before the start,
  or a start and an end that both fit two ranges) has no codes: every row of the player is null, and the read goes on.
- Own actions are not read for SkillCorner: no own-action proof.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pyarrow as pa

from silly_kicks.ingest._on_pitch import (
    Instant,
    Key,
    PlayerCodes,
    _key,
    _micros,
    _nullable_micros,
    spans_from_changes,
)

__all__ = ["HALF_TIME_BAND_US", "on_pitch_codes"]

HALF_TIME_BAND_US = 2_000_000
"""The band around a period's first and last frame time in which an edge or a clock time is a change at the break
(2 s)."""


class _Frames:
    """The tracking frames of one match in raw-frame order, with each period's bounds."""

    def __init__(self, tracking: pa.Table, period_zero_us: Mapping[int, int]) -> None:
        first: dict[int, tuple[int, int]] = {}
        for f, p, ts in zip(
            tracking.column("frame_id").to_pylist(),
            tracking.column("period_id").to_pylist(),
            _micros(tracking.column("timestamp")),
            strict=True,
        ):
            first.setdefault(f, (p, ts))
        order = sorted(first)
        self.raw = np.array(order, dtype=np.int64)
        self.period = np.array([first[f][0] for f in order], dtype=np.int64)
        self.time = np.array([first[f][1] for f in order], dtype=np.int64)
        self.periods = sorted({int(p) for p in self.period.tolist()})
        self.t0 = {p: int(self.time[self.period == p].min()) for p in self.periods}
        self.t1 = {p: int(self.time[self.period == p].max()) for p in self.periods}
        self.i0 = {p: int(np.flatnonzero(self.period == p)[0]) for p in self.periods}
        self.i1 = {p: int(np.flatnonzero(self.period == p)[-1]) for p in self.periods}
        self.zero = period_zero_us

    def key(self, i: int) -> Key:
        return (int(self.period[i]), int(self.time[i]))

    def start_index(self, raw: int) -> int:
        """The first frame at or after ``raw`` (the last frame if none)."""
        return min(int(np.searchsorted(self.raw, raw, side="left")), self.raw.size - 1)

    def end_index(self, raw: int) -> int:
        """The last frame at or before ``raw`` (the first frame if none)."""
        return max(int(np.searchsorted(self.raw, raw, side="right")) - 1, 0)

    def near_edge(self, i: int) -> tuple[bool, bool]:
        """Whether frame ``i`` lies within the band of its period's first and of its last frame time."""
        p, t = int(self.period[i]), int(self.time[i])
        return abs(t - self.t0[p]) <= HALF_TIME_BAND_US, abs(t - self.t1[p]) <= HALF_TIME_BAND_US

    def clock_range(self, p: int) -> tuple[int, int]:
        return self.t0[p] + self.zero[p], self.t1[p] + self.zero[p]


@dataclass(frozen=True)
class _ClockCode:
    """A clock time read as instants: one (decided or at the break) or two (the earlier and the later period)."""

    readings: tuple[Instant, ...]


def _after(key: Key) -> Key:
    return (key[0], key[1] + 1)


def _frames_read(frames: _Frames, team_id: str, entries: list[tuple[int, int]]) -> PlayerCodes:
    intervals: list[tuple[int, int]] = []
    for a, b in entries:
        ia, ib = frames.start_index(a), frames.end_index(b)
        if frames.near_edge(ia)[0]:
            ia = frames.i0[int(frames.period[ia])]
        if frames.near_edge(ib)[1]:
            ib = frames.i1[int(frames.period[ib])]
        if ia <= ib:
            intervals.append((ia, ib))
    merged: list[tuple[int, int]] = []
    for ia, ib in sorted(intervals):
        if merged and ia <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ib))  # overlapping entries: on over their union
        else:
            merged.append((ia, ib))
    changes: list[tuple[Instant, bool | None]] = []
    instants: list[Instant] = []
    for ia, ib in merged:
        changes += [(Instant(*frames.key(ia)), True), (Instant(*_after(frames.key(ib))), False)]
        instants += [Instant(*frames.key(i)) for i in (ia, ib) if not any(frames.near_edge(i))]
    return PlayerCodes(team_id=team_id, spans=spans_from_changes(False, changes), instants=tuple(instants))


def _clock_code(frames: _Frames, clock: int, kind: str) -> _ClockCode | None:
    """The instants of a clock time ``clock`` (µs, match clock) for a ``start`` or ``end`` code; ``None`` if it lies in
    no period's clock range."""
    periods = frames.periods
    last, first_p = periods[-1], periods[0]
    half = [p for p in periods if p != last and abs(clock - frames.clock_range(p)[1]) <= HALF_TIME_BAND_US]
    later_first = [q for q in periods if q != first_p and abs(clock - frames.clock_range(q)[0]) <= HALF_TIME_BAND_US]
    if later_first and not half:
        half = [max(p for p in periods if p < later_first[0])]
    if half:
        p = half[0]
        if kind == "end":
            return _ClockCode((Instant(p, frames.t1[p] + 1, banded=False),))
        nxt = min(q for q in periods if q > p)
        return _ClockCode((Instant(nxt, frames.t0[nxt], banded=False),))
    hits = [p for p in periods if frames.clock_range(p)[0] <= clock <= frames.clock_range(p)[1]]
    if not hits:
        return None
    return _ClockCode(tuple(Instant(p, clock - frames.zero[p]) for p in hits))


@dataclass
class _ClockPlayer:
    pid: str
    team_id: str
    start: _ClockCode | None  # None: on from the start of the data (a start of 0)
    end: _ClockCode | None  # None: on to the end of the data
    start_clock: int | None
    end_clock: int | None


def _off_side_rows(rows: np.ndarray, at: Key, kind: str) -> int:
    """The rows of a player on the off side of an instant: at or after it for an exit, before it for an entry."""
    k = _key(at)
    return int((rows >= k).sum()) if kind == "exit" else int((rows < k).sum())


def on_pitch_codes(tables: Mapping[str, pa.Table], period_zero_us: Mapping[int, int]) -> dict[str, PlayerCodes]:
    """Each player's codes from the ``players``, ``players_skillcorner``, ``player_periods_skillcorner`` and
    ``tracking`` tables of one match; none with no tracking frame."""
    tracking = tables["tracking"]
    if tracking.num_rows == 0:
        return {}
    frames = _Frames(tracking, period_zero_us)
    players = tables["players"]
    team_of = dict(zip(players.column("player_id").to_pylist(), players.column("team_id").to_pylist(), strict=True))
    entries: dict[str, list[tuple[int, int]]] = {}
    pp = tables["player_periods_skillcorner"]
    for pid, a, b in zip(
        pp.column("player_id").to_pylist(),
        pp.column("start_frame_id").to_pylist(),
        pp.column("end_frame_id").to_pylist(),
        strict=True,
    ):
        if a is not None and b is not None:
            entries.setdefault(pid, []).append((a, b))
    keys_of: dict[str, list[int]] = {}
    for pid, p, ts in zip(
        tracking.column("player_id").to_pylist(),
        tracking.column("period_id").to_pylist(),
        _micros(tracking.column("timestamp")),
        strict=True,
    ):
        keys_of.setdefault(pid, []).append(_key((p, ts)))
    rows_of = {pid: np.array(v, dtype=np.int64) for pid, v in keys_of.items()}
    codes: dict[str, PlayerCodes] = {}
    clock_players: list[_ClockPlayer] = []
    companion = tables["players_skillcorner"]
    for pid, st, en in zip(
        companion.column("player_id").to_pylist(),
        _nullable_micros(companion.column("start_time")),
        _nullable_micros(companion.column("end_time")),
        strict=True,
    ):
        team_id = team_of[pid]
        if pid in entries:
            codes[pid] = _frames_read(frames, team_id, entries[pid])
            continue
        if st is None:
            continue  # neither frames nor a start time: no codes, every row null
        start = None if st is None or st == 0 else _clock_code(frames, st, "start")
        end = None if en is None else _clock_code(frames, en, "end")
        if (st not in (None, 0) and start is None) or (en is not None and end is None):
            continue  # a clock time in no period's range: no codes, every row null
        clock_players.append(_ClockPlayer(pid, team_id, start, end, st, en))
    _decide_clock_players(clock_players, rows_of, codes)
    return codes


def _kind(player: _ClockPlayer) -> str:
    if player.end_clock is not None and player.start_clock in (None, 0):
        return "exit"
    if player.end_clock is None:
        return "entry"
    return "both"


def _decide_clock_players(
    players: list[_ClockPlayer], rows_of: Mapping[str, np.ndarray], codes: dict[str, PlayerCodes]
) -> None:
    """The codes of the clock-read players, with the pair rule for a clock time that fits two periods."""

    def two(code: _ClockCode | None) -> bool:
        return code is not None and len(code.readings) == 2

    ambiguous = {p.pid: p for p in players if two(p.start) or two(p.end)}
    chosen: dict[str, int] = {}  # pid -> index of the reading (0 earlier, 1 later) that the pair rule decides
    for pid, p in ambiguous.items():
        kind = _kind(p)
        if kind == "both":
            continue
        want = "entry" if kind == "exit" else "exit"
        clock = p.end_clock if kind == "exit" else p.start_clock
        partners = [
            q
            for q in ambiguous.values()
            if q.pid != pid
            and _kind(q) == want
            and q.team_id == p.team_id
            and (q.end_clock if want == "exit" else q.start_clock) == clock
        ]
        if len(partners) != 1:
            continue
        q = partners[0]
        q_clock = q.end_clock if want == "exit" else q.start_clock
        q_partners = [
            r
            for r in ambiguous.values()
            if r.pid != q.pid
            and _kind(r) == kind
            and r.team_id == q.team_id
            and (r.end_clock if kind == "exit" else r.start_clock) == q_clock
        ]
        if len(q_partners) != 1:
            continue
        mine = p.end if kind == "exit" else p.start
        theirs = q.end if want == "exit" else q.start
        if mine is None or theirs is None or len(mine.readings) != 2 or len(theirs.readings) != 2:
            continue
        empty = np.empty(0, dtype=np.int64)
        left = [
            r
            for r in (0, 1)
            if _off_side_rows(rows_of.get(pid, empty), mine.readings[r].at, kind) == 0
            and _off_side_rows(rows_of.get(q.pid, empty), theirs.readings[r].at, want) == 0
        ]
        if len(left) == 1:
            chosen[pid] = left[0]
    for p in players:
        choice = chosen.get(p.pid)
        # An undecided code keeps both readings: the change to None at the earlier one leaves the rows between the two
        # readings with no span (null), and the change at the later one takes the code's value.
        changes: list[tuple[Instant, bool | None]] = []
        for code, after in ((p.start, True), (p.end, False)):
            if code is not None:
                readings = _readings(code, choice)
                changes += [(r, None) for r in readings[:-1]] + [(readings[-1], after)]
        if not _in_time_order(changes):
            continue  # the readings that the file allows do not give one side: no codes, every row null
        codes[p.pid] = PlayerCodes(
            team_id=p.team_id,
            spans=spans_from_changes(p.start is None, changes),
            instants=tuple(instant for instant, _ in changes),
        )


def _in_time_order(changes: list[tuple[Instant, bool | None]]) -> bool:
    keys = [_key(instant.at) for instant, _ in changes]
    return all(a <= b for a, b in pairwise(keys))


def _readings(code: _ClockCode, choice: int | None) -> tuple[Instant, ...]:
    """The readings of a code that stay: the decided one, or both when the pair rule does not decide."""
    if len(code.readings) == 2 and choice is not None:
        return (code.readings[choice],)
    return code.readings
