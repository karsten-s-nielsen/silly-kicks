"""The Gradient Sports codes of the off-pitch mark (ADR-144): each player's coded changes, from the match's tables.

- Lineup: ``players.is_starter`` (the roster's ``started``).
- ``gameEvents.gameEventType`` ``SUB``: ``gameEvents.playerOffId`` is off from the event's instant;
  ``gameEvents.playerOnId`` is on.
- ``OFF``: ``gameEvents.playerOffId`` is off from the instant. With ``gameEvents.playerOffType`` ``R`` the player is
  off to the end. With ``I`` the player is off until the next on-code of the player (an ``ON``, or a ``SUB`` that puts
  the player on); with no later on-code, the state after the ``OFF`` is not decided. Any other ``playerOffType``
  leaves the state after the ``OFF`` not decided (the codes do not say that the player left for good).
- ``ON``: ``gameEvents.playerOnId`` is on from the instant.
- The instant of an event: the frame whose ``frames_gradientsports.video_time`` is nearest to the event's
  ``startTime`` (both are video times), as that frame's
  ``(period_id, timestamp)`` of ``tracking``. A gap over :data:`TOLERANCE_US` between the two video times puts the
  event in a break: its instant has no band (``Instant.banded`` false). Such a frame is more than 1 s from the event,
  so its order is certain: when the frame is before the event, the instant is 1 µs after the frame, so the frame keeps
  its earlier state; when the frame is after the event, the instant is the frame's time.
- An own action: an ``events`` row of the player whose ``gameEvents.gameEventType`` is not ``SUB``, ``OFF`` or ``ON``,
  at its instant by the same map. An action with no frame within :data:`TOLERANCE_US` proves nothing.
- A code with no instant (no ``startTime``, or no frame to map it to) leaves its player's state undecided throughout:
  the player has no codes, so every row of the player is null.
- With no events file (``events_read`` false) no code decides a span: the result is no codes, so every row is null.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pyarrow as pa

from silly_kicks.ingest._on_pitch import (
    TOLERANCE_US,
    Instant,
    Key,
    PlayerCodes,
    _nullable_micros,
    codes_from_changes,
)

__all__ = ["CODE_TYPES", "on_pitch_codes"]

CODE_TYPES = frozenset({"SUB", "OFF", "ON"})
"""The ``gameEvents.gameEventType`` codes that change a player's state: never an own action."""

_TYPE = "gameEvents.gameEventType"
_OFF_ID, _ON_ID, _OFF_TYPE, _START = (
    "gameEvents.playerOffId",
    "gameEvents.playerOnId",
    "gameEvents.playerOffType",
    "startTime",
)


class _FrameMap:
    """The nearest frame by video time: its ``(period_id, timestamp)`` and the gap, µs."""

    def __init__(self, tables: Mapping[str, pa.Table]) -> None:
        stamps: dict[tuple[int, int], int] = {}
        for name in ("tracking", "tracking_unidentified"):
            t = tables[name]
            for p, f, ts in zip(
                t.column("period_id").to_pylist(),
                t.column("frame_id").to_pylist(),
                _nullable_micros(t.column("timestamp")),
                strict=True,
            ):
                if ts is not None:  # the column is not nullable; the check narrows the type
                    stamps.setdefault((p, f), ts)
        frames = tables["frames_gradientsports"]
        rows = [
            (vt, p, f)
            for p, f, c, vt in zip(
                frames.column("period_id").to_pylist(),
                frames.column("frame_id").to_pylist(),
                frames.column("copy_index").to_pylist(),
                _nullable_micros(frames.column("video_time")),
                strict=True,
            )
            if c == 0 and vt is not None and (p, f) in stamps
        ]
        rows.sort()
        self._video = np.array([r[0] for r in rows], dtype=np.int64)
        self._keys: list[Key] = [(r[1], stamps[(r[1], r[2])]) for r in rows]

    def at(self, video_us: int | None) -> tuple[Key, int, bool] | None:
        """The nearest frame's key, the gap to it, and whether the frame is before the time; ``None`` with no time or
        no frame."""
        if video_us is None or self._video.size == 0:
            return None
        k = int(np.searchsorted(self._video, video_us))
        candidates = [i for i in (k - 1, k) if 0 <= i < self._video.size]
        best = min(candidates, key=lambda i: (abs(int(self._video[i]) - video_us), i))
        frame_video = int(self._video[best])
        return self._keys[best], abs(frame_video - video_us), frame_video < video_us


def on_pitch_codes(tables: Mapping[str, pa.Table], *, events_read: bool) -> dict[str, PlayerCodes]:
    """Each player's codes from the ``players``, ``events``, ``events_gradientsports``, ``frames_gradientsports``,
    ``tracking`` and ``tracking_unidentified`` tables of one match; none with no events file."""
    if not events_read:
        return {}
    players = tables["players"]
    lineup = list(
        zip(
            players.column("player_id").to_pylist(),
            players.column("team_id").to_pylist(),
            players.column("is_starter").to_pylist(),
            strict=True,
        )
    )
    frame_map = _FrameMap(tables)
    provider = tables["events_gradientsports"]
    by_key = {
        (e, c): i
        for i, (e, c) in enumerate(
            zip(provider.column("event_id").to_pylist(), provider.column("copy_index").to_pylist(), strict=True)
        )
    }
    kind = provider.column(_TYPE).to_pylist()
    off_id = provider.column(_OFF_ID).to_pylist()
    on_id = provider.column(_ON_ID).to_pylist()
    off_type = provider.column(_OFF_TYPE).to_pylist()
    start = _nullable_micros(provider.column(_START))
    events = tables["events"]
    coded: list[tuple[str, Instant, str]] = []  # (player, instant, change: "on", "SUB", or the playerOffType)
    actions: list[tuple[str, Key]] = []
    unplaced: set[str] = set()
    for event_id, copy_index, player in zip(
        events.column("event_id").to_pylist(),
        events.column("copy_index").to_pylist(),
        events.column("player_id").to_pylist(),
        strict=True,
    ):
        i = by_key[(event_id, copy_index)]
        mapped = frame_map.at(start[i])
        named = [
            (pid, change)
            for pid, change in (
                (off_id[i] if kind[i] in ("SUB", "OFF") else None, "SUB" if kind[i] == "SUB" else off_type[i]),
                (on_id[i] if kind[i] in ("SUB", "ON") else None, "on"),
            )
            if pid is not None
        ]
        if kind[i] in CODE_TYPES:
            if mapped is None:
                unplaced.update(pid for pid, _ in named)
                continue
            at, gap, frame_before = mapped
            banded = gap <= TOLERANCE_US
            # In a break the frame's order against the event is certain: a frame before it keeps its earlier state.
            instant = Instant(at[0], at[1] + (1 if frame_before and not banded else 0), banded=banded)
            coded.extend((pid, instant, change or "") for pid, change in named)
        elif player is not None and mapped is not None and mapped[1] <= TOLERANCE_US:
            actions.append((player, mapped[0]))
    lineup = [entry for entry in lineup if entry[0] not in unplaced]
    return codes_from_changes(lineup, _changes(coded), actions)


def _changes(coded: list[tuple[str, Instant, str]]) -> list[tuple[str, Instant, bool | None]]:
    """The value of each code from its instant on: on true; ``SUB`` off and ``OFF`` (``R``) false; ``OFF`` (``I``)
    false only before a later on-code of the player; any other ``OFF`` not decided."""
    order = sorted(range(len(coded)), key=lambda j: (coded[j][1].period_id, coded[j][1].timestamp, j))
    last_on = {coded[j][0]: n for n, j in enumerate(order) if coded[j][2] == "on"}
    changes: list[tuple[str, Instant, bool | None]] = []
    for n, j in enumerate(order):
        pid, instant, change = coded[j]
        if change == "on":
            value: bool | None = True
        elif change in ("SUB", "R"):
            value = False
        elif change == "I":
            value = False if last_on.get(pid, -1) > n else None
        else:
            value = None
        changes.append((pid, instant, value))
    return changes
