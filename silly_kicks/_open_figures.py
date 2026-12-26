"""The figures of a match that have more than one possible value, because an action of the match has no time."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values, in_the_middle, scan_rows, time_range
from silly_kicks.id_compat import _id_keys


class OpenFigure(NamedTuple):
    """A figure of a match that has more than one possible value, because an action of the match has no time.

    ``lowest`` and ``highest`` are values that a possible table gives. ``can_be_missing``: at some place there is none.
    With at most two such actions, in one gap of the match, the range misses no value by more than 0.01 %. It can be
    narrower than the true one, or the figure can be no ``OpenFigure`` at all, with two gaps near each other (also for
    a count), for a mean, a share or a probability over more than one gap, and with three or more such actions in a gap.
    A count per minute whose minutes can go to 0 has no highest value: ``can_be_missing`` is true, and ``highest`` says
    nothing. An action after which no action of its period has a time is read until it has passed the last time limit
    of the function, so a figure that counts seconds can be higher still.

    Examples
    --------
    >>> from silly_kicks.team_metrics import OpenFigure
    >>> OpenFigure(1, 7, "pass_tempo", 14.2, 14.6, False).highest
    14.6
    """

    game_id: Any
    team_id: Any
    figure: str
    lowest: float
    highest: float
    can_be_missing: bool


_Figures = Callable[[pd.DataFrame], pd.DataFrame]


def figures_over_range(actions: pd.DataFrame, figures: _Figures, limits: Collection[float]) -> tuple[OpenFigure, ...]:
    """Each figure that has another value at another place of the actions with no time, by match, team and figure.

    ``figures`` takes a table of many matches and gives one row per ``(game_id, team_id)``. ``limits`` are the seconds
    that it compares the distance of two actions with, 0 s with them: a figure can jump only where one is passed. So
    each gap with such actions is read at its places (:func:`_places_in_a_gap`), with the others in the middle. One more
    table for each lowest and highest value holds the best place of each gap.

    Examples
    --------
    >>> times = {"game_id": 1, "team_id": [7, 8, 7], "period_id": 1, "time_seconds": [0.0, None, 9.0]}
    >>> def seconds_to_the_next(t):
    ...     wait = t.groupby("game_id")["time_seconds"].diff(-1).abs()
    ...     return t.assign(wait=wait).groupby(["game_id", "team_id"], as_index=False)["wait"].sum()
    >>> [o.highest for o in figures_over_range(pd.DataFrame(times), seconds_to_the_next, {0.0})]
    [9.0, 9.0]
    """
    first, last = time_range(actions)
    if first is last:
        return ()
    steps = np.array([s * w + d for w in limits if np.isfinite(w) for s in (-1, 1) for d in (-1e-3, 0.0, 1e-3)])
    keyed = in_the_middle(actions).assign(**{c: _id_keys(actions[c]) for c in ("game_id", "team_id")})
    order, out = scan_rows(keyed, first), []
    ids, first, last = actions[["game_id", "team_id"]].iloc[order], first[order], last[order]
    for _, match in keyed.iloc[order].reset_index(drop=True).groupby("game_id", sort=False):
        for figure in _open_in_match(match, first[match.index], last[match.index], figures, steps):
            row = match.index[match["team_id"].eq(figure.team_id).fillna(False).astype(bool)][0]
            spelled = {"game_id": ids["game_id"].iloc[match.index[0]], "team_id": ids["team_id"].iloc[row]}
            out.append(figure._replace(**spelled))
    return tuple(out)


def _open_in_match(
    match: pd.DataFrame, low: np.ndarray, high: np.ndarray, figures: _Figures, steps: np.ndarray
) -> list[OpenFigure]:
    """The search of :func:`figures_over_range` in one match, whose rows stand in the order of a scan with the range of
    their time."""
    seconds, period = match["time_seconds"].to_numpy(), float_values(match["period_id"])
    moved = np.flatnonzero((low < high) & ~np.isnan(seconds))
    if not len(moved):
        return []
    middle, teams, found = seconds[moved], match["team_id"].dropna().unique(), []

    def read(legs: np.ndarray) -> list[str]:
        """Add the figures of one table for each leg, the seconds of the rows ``moved``; a call takes 100 tables."""
        names = []
        for some in np.split(legs, range(100, len(legs), 100)):
            times, table = np.tile(seconds, (len(some), 1)), np.arange(len(some))
            times[:, moved] = some
            many = pd.concat([match] * len(some), ignore_index=True)
            got = figures(many.assign(game_id=table.repeat(len(match)), time_seconds=times.ravel()))
            got = got.set_index(["game_id", "team_id"]).reindex(pd.MultiIndex.from_product([list(table), list(teams)]))
            found.append(got.to_numpy(dtype=np.float64, na_value=np.nan).reshape(len(some), -1))
            names = list(got.columns)
        return names

    names = read(middle[None])
    best = np.tile(middle, (2, found[0].size, 1))
    ends, gap = np.unique(np.column_stack([period, low, high])[moved], axis=0, return_inverse=True)
    for g, (own, a, b) in enumerate(ends):
        mine, done = gap.ravel() == g, len(found)
        places = _places_in_a_gap(int(mine.sum()), a, b, seconds[(low == high) & (period == own)], steps)
        legs = np.tile(middle, (len(places) + 1, 1))
        legs[1:, mine] = places
        read(legs[1:])
        values = np.concatenate([found[0], *found[done:]])
        for side, sign in zip(best, (1, -1), strict=True):
            side[:, mine] = legs[np.where(np.isnan(values), np.inf, sign * values).argmin(axis=0)][:, mine]
    read(np.unique(best.reshape(-1, len(moved)), axis=0))
    values = np.concatenate(found)
    lowest, highest, lost = np.fmin.reduce(values), np.fmax.reduce(values), np.isnan(values).any(axis=0)
    moves = highest - lowest > 1e-9 * np.maximum(abs(highest), 1e-3)
    keys = [(match["game_id"].iloc[0], team, name) for team in teams for name in names]
    is_open = np.flatnonzero(moves | (lost & ~np.isnan(lowest)))
    return [OpenFigure(*keys[k], float(lowest[k]), float(highest[k]), bool(lost[k])) for k in is_open]


def _places_in_a_gap(n: int, low: float, high: float, beside: np.ndarray, steps: np.ndarray) -> list[list[float]]:
    """The seconds at which the search reads the ``n`` actions of one gap: its two ends, and each limit seen from a row
    of the period with a time (``beside``) with 1 ms to each side (``steps``). Two actions take each pair of these
    places in their order, and each place of one of them with each limit from it. Three or more take two places."""
    high = high if np.isfinite(high) else low + n * steps.max()  # each action has passed the last limit there
    near = [low, high, *(beside[:, None] + steps).ravel()]
    places = list({round(p, 6): p for p in reversed(near) if low <= p <= high}.values())
    if n == 1:
        return [[p] for p in places]
    pairs = [sorted((p, q)) for p in places for q in (*places, *(p + steps if n == 2 else ()))]
    once = {(round(p, 6), round(q, 6)): (p, q) for p, q in pairs if low <= p and q <= high}
    return [[p] * k + [q] * (n - k) for p, q in once.values() for k in (range(1, n) if p < q else (n,))]
