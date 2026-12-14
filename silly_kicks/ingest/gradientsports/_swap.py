"""The GS team-list swap test (the owner's decision of 2026-12-13, option A, relayed by the supervisor as C-394; the
test form ruled in C-398; spec §8.3).

In some GS periods the provider puts each team's positions under the other team's list. The keeper anchor of ADR-035
then reads a mirrored period and flips the direction, but the direction was right and the lists were wrong. The
player on the ball tells the two cases apart, and it needs no shirt label (the labels are not the players' own in
these periods, C-395):

- A vote: one record with an acting team (from the record itself, not from a list), a ball with ``x`` and ``y``, and
  both lists. The list item nearest the ball, of both lists, within :data:`NEAR_M` metres, is in the acting team's
  list (``own``) or in the other list (``other``). A record with no item that near gives no vote.
- A period's decision, once from all its votes: swapped where the share of ``other`` votes is above
  :data:`SWAP_SHARE`; not swapped otherwise; not decided with fewer than :data:`MIN_VOTES` votes.

Held (64 GS matches, 138 event periods of 1 to 4): the 8 swapped periods give shares from 0.792 to 0.905; the other
130 give 0.246 at most; each period has 167 votes or more (``swap_probe.py``, C-398).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from silly_kicks.ingest.gradientsports._tables import EVENT_PLAYERS_GRADIENTSPORTS
from silly_kicks.ingest.schema import EVENTS

__all__ = ["MIN_VOTES", "NEAR_M", "SWAP_SHARE", "SwapVotes", "decisions", "event_votes", "swap_sides", "vote"]

NEAR_M = 3.0
"""The largest distance (m) from the ball at which a list item is the player on the ball."""
SWAP_SHARE = 0.5
"""A period is swapped where the share of ``other`` votes is above this: most players on the ball are in the other
list."""
MIN_VOTES = 30
"""A period with fewer votes is not decided (held: 0 such periods; the least held count is 167)."""

_E = {
    name: EVENTS.schema.get_field_index(name) for name in ("event_id", "copy_index", "period_id", "team_id", "x", "y")
}
_P = {
    name: EVENT_PLAYERS_GRADIENTSPORTS.schema.get_field_index(name)
    for name in ("event_id", "copy_index", "side", "x", "y")
}


@dataclass(frozen=True)
class SwapVotes:
    """The votes of one period.

    Examples:
        >>> SwapVotes(own=5, other=40).swapped, SwapVotes(own=40, other=5).swapped, SwapVotes(own=1, other=2).swapped
        (True, False, None)
        >>> SwapVotes(own=15, other=15).swapped  # a tie is not above the share: not swapped
        False
    """

    own: int = 0
    other: int = 0

    @property
    def total(self) -> int:
        return self.own + self.other

    @property
    def share(self) -> float | None:
        """The share of ``other`` votes; ``None`` with no vote."""
        return self.other / self.total if self.total else None

    @property
    def swapped(self) -> bool | None:
        """``True`` swapped, ``False`` not swapped, ``None`` not decided (fewer than :data:`MIN_VOTES` votes)."""
        if self.total < MIN_VOTES:
            return None
        return self.other / self.total > SWAP_SHARE


def vote(
    ball: tuple[float | None, float | None],
    own: Iterable[tuple[float | None, float | None]],
    other: Iterable[tuple[float | None, float | None]],
) -> str | None:
    """The list of the item nearest the ball, within :data:`NEAR_M`: ``"own"``, ``"other"``, or ``None``.

    Positions are in one frame (the provider's, as given); an item or a ball with no position is skipped. Of two
    items at the same distance, the acting team's list wins.

    Examples:
        >>> vote((0.0, 0.0), [(5.0, 0.0)], [(1.0, 1.0)]), vote((0.0, 0.0), [(1.0, 0.0)], [(2.0, 0.0)])
        ('other', 'own')
        >>> vote((0.0, 0.0), [(4.0, 0.0)], [(0.0, 3.5)]), vote((None, 0.0), [(0.0, 0.0)], [])
        (None, None)
    """
    bx, by = ball
    if bx is None or by is None:
        return None
    best: tuple[float, int] | None = None
    for rank, items in enumerate((own, other)):  # rank 0 (own) wins a tie
        for x, y in items:
            if x is None or y is None:
                continue
            candidate = (math.hypot(x - bx, y - by), rank)
            if best is None or candidate < best:
                best = candidate
    if best is None or best[0] > NEAR_M:
        return None
    return "own" if best[1] == 0 else "other"


def event_votes(
    events: Sequence[Sequence[object]],
    players: Sequence[Sequence[object]],
    *,
    home_team_id: str,
    away_team_id: str,
    periods: Iterable[int],
) -> dict[int, SwapVotes]:
    """The votes of each period in ``periods`` from the event records: ``events`` rows with the ball as given, and
    their ``event_players_gradientsports`` rows with the positions and ``side`` as given (both from the events map,
    before any orientation). A record with no acting team of the match gives no vote. Each period in ``periods`` has
    an entry (no vote: zero counts).
    """
    wanted = set(periods)
    lists: dict[tuple[object, object], dict[str, list[tuple[float | None, float | None]]]] = defaultdict(
        lambda: {"home": [], "away": []}
    )
    for row in players:
        key = (row[_P["event_id"]], row[_P["copy_index"]])
        lists[key][str(row[_P["side"]])].append((_real(row[_P["x"]]), _real(row[_P["y"]])))
    counts: dict[int, list[int]] = {period: [0, 0] for period in sorted(wanted)}
    sides = {home_team_id: ("home", "away"), away_team_id: ("away", "home")}
    for row in events:
        period, team = row[_E["period_id"]], row[_E["team_id"]]
        if period not in wanted or team not in sides:
            continue
        held = lists.get((row[_E["event_id"]], row[_E["copy_index"]]))
        if held is None or not held["home"] or not held["away"]:
            continue
        own, other = sides[cast(str, team)]
        result = vote((_real(row[_E["x"]]), _real(row[_E["y"]])), held[own], held[other])
        if result is not None:
            counts[cast(int, period)][0 if result == "own" else 1] += 1
    return {period: SwapVotes(own=own, other=other) for period, (own, other) in counts.items()}


def decisions(votes: Mapping[int, SwapVotes]) -> dict[int, bool | None]:
    """Each period's decision (:attr:`SwapVotes.swapped`)."""
    return {period: v.swapped for period, v in votes.items()}


def _real(value: object) -> float | None:
    return None if value is None else float(cast(float, value))


_SWAPPED_SIDE = {"home": "away", "away": "home"}


def swap_sides(
    players: Sequence[tuple[object, ...]], source_periods: Sequence[int], swapped: Iterable[int]
) -> list[tuple[object, ...]]:
    """The ``event_players_gradientsports`` rows with ``side`` put back under the right team in each swapped period:
    ``home`` becomes ``away`` and ``away`` becomes ``home``. ``index`` and the provider's labels stay as given, so the
    key (``side``, ``index``) stays unique. ``source_periods`` holds the provider's period of each row's record, so a
    shoot-out row (period 5) follows the period its record was moved from (C-404).

    Examples:
        >>> rows = [("g", "e", 0, "home", 0), ("g", "e", 0, "away", 0), ("g", "f", 0, "home", 0)]
        >>> [row[3] for row in swap_sides(rows, [3, 3, 1], {3})]
        ['away', 'home', 'home']
    """
    periods = set(swapped)
    side = _P["side"]
    out: list[tuple[object, ...]] = []
    for row, period in zip(players, source_periods, strict=True):
        if period in periods:
            row = (*row[:side], _SWAPPED_SIDE[str(row[side])], *row[side + 1 :])
        out.append(row)
    return out
