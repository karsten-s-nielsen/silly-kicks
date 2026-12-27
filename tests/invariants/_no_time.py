"""An action with no time: made tables, the places that it can have, and the comparison of a function with them.

R is an action with no ``time_seconds``. Its place in the order is known, so its time lies between its neighbours. A
place is one table with a time for each R. This module makes the places from the rows of the table and not with
``silly_kicks._missing.time_range``, so an error of the library shows.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from silly_kicks.spadl import config as spadlconfig

MS = 0.001
#: Two kinds of table in which the rule never keeps a wrong value and can call a sure value open: an R in each of two
#: gaps, and more than one row with no number beside a possession. Each other table is read in full.
TWO_GAPS, OPEN_ROWS = PRICED = ("two gaps", "more than one open row")
#: A kind of table in which R itself has an answer that each place gives.
OWN_ROW = "the row of R"
#: The column of a made table that says which action is R, also at a place.
IS_R = "is_r"


def actions(*rows: str) -> pd.DataFrame:
    """A made table of one match. A row is "team type second" and then any of: "fail" or another result, "P2" (its
    period, 1 by default), "by=12", "xg=0.3", "at=88,30", "to=100,34". The second of R is "?"."""
    out = []
    for i, row in enumerate(rows):
        team, kind, second, *rest = row.split()
        named = dict(word.split("=") for word in rest if "=" in word)
        result = next((word for word in rest if word in spadlconfig.results), "success")
        x, y = map(float, named.get("at", f"{3.3 + 6.5625 * (i % 16)},{2.8 + 5.6 * (i // 16)}").split(","))
        end_x, end_y = map(float, named.get("to", f"{x},{y}").split(","))
        shot = kind.startswith("shot")
        out.append(
            {
                "game_id": 1,
                "period_id": next((int(word[1:]) for word in rest if word in ("P1", "P2")), 1),
                "action_id": i,
                "time_seconds": np.nan if second == "?" else float(second),
                "team_id": int(team),
                "player_id": int(named.get("by", int(team) * 10 + i % 3)),
                "start_x": x,
                "start_y": y,
                "end_x": end_x,
                "end_y": end_y,
                "type_id": spadlconfig.actiontype_id[kind],
                "type_name": kind,
                "result_id": spadlconfig.result_id[result],
                "result_name": result,
                "bodypart_id": spadlconfig.bodypart_id["foot"],
                "bodypart_name": "foot",
                "xg": float(named.get("xg", 0.1 + i / 100)) if shot else np.nan,
                "pressure": 0.5,
            }
        )
    table = pd.DataFrame(out)
    return table.assign(**{IS_R: table["time_seconds"].isna()})


def frames(*seconds: float, ball: tuple[float, float] = (93.0, 62.0)) -> pd.DataFrame:
    """Made frames of the match of :func:`actions` in its first period, one at each second. Team 1 attacks the goal at
    x = 105. Its player 10 has the ball, and everyone moves a little."""
    side = {1: (1.0, 4.0, "ltr"), 2: (-1.0, 101.0, "rtl")}
    out = []
    for i, second in enumerate(seconds):
        one = {"game_id": 1, "period_id": 1, "frame_id": 100 + i, "time_seconds": second, "frame_rate": 25.0}
        one |= {"z": 0.0, "ball_state": "alive", "source_provider": "test", "speed_source": "native"}
        x, y = ball[0] + 0.1 * i, ball[1] - 0.1 * i
        rows: list[tuple] = [(None, None, x, y, 1.0)]
        for team, (way, line, _) in side.items():
            rows.append((team, team, line, 34.0 + 0.1 * i, 0.5))
            for k in range(5):
                back = 82.0 if team == 2 else 60.0
                rows.append((team, team * 10 + k, back + 4.0 * k + 0.2 * i * way, 12.0 + 11.0 * k, 2.0 + 0.3 * k))
        for team, player, px, py, speed in rows:
            px, py = {10: (x - 0.3, y), 24: (x + 1.5, y - 1.0)}.get(player, (px, py))  # the carrier and a presser
            out.append(
                {
                    **one,
                    "team_id": team,
                    "player_id": player,
                    "is_ball": team is None,
                    "is_goalkeeper": player in side,
                    "x": px,
                    "y": py,
                    "vx": speed,
                    "vy": 0.1,
                    "speed": speed,
                    "team_attacking_direction": side[team][2] if team else None,
                    "team_in_possession": 1,
                }
            )
    return pd.DataFrame(out).astype({"team_id": "Int64", "player_id": "Int64"})


@dataclass(frozen=True)
class Gap:
    """Some R that stand together, and the earliest and the latest second of their range."""

    rows: tuple[int, ...]
    period: int
    low: float
    high: float


def gaps(table: pd.DataFrame) -> list[Gap]:
    """The gaps of a table that stands in its order."""
    out = []
    for period, rows in table.groupby("period_id", sort=True):
        times = rows["time_seconds"].tolist()
        for missing, run in itertools.groupby(range(len(times)), key=lambda i: math.isnan(times[i])):
            if not missing:
                continue
            place = list(run)
            high = times[place[-1] + 1] if place[-1] + 1 < len(times) else math.inf
            low = times[place[0] - 1] if place[0] else min(0.0, high)
            out.append(Gap(tuple(rows.index[place]), int(str(period)), low, high))
    return out


def _seconds(table: pd.DataFrame, gap: Gap, limits: Collection[float], moments: Collection[float]) -> list[float]:
    """The places of one R of a gap: its two ends, each whole second, each moment of a frame, and each second that is
    a limit away from another row or from a moment, with 1 ms to each side."""
    timed = table.loc[table["period_id"].eq(gap.period), "time_seconds"].dropna().tolist()
    past = max([gap.low, *moments]) + max(limits, default=0.0) + 1.0  # past the last limit where no row ends the range
    end = gap.high if gap.high < math.inf else past
    edges = [at + side * limit for at in (*timed, *moments) for limit in (0.0, *limits) for side in (-1, 1)]
    found = {gap.low, end, *map(float, range(math.ceil(gap.low), math.floor(end) + 1))}
    found |= {edge + step for edge in edges for step in (-MS, 0.0, MS)}
    return sorted(second for second in found if gap.low <= second <= end)


def _after(first: float, seconds: list[float], limits: Collection[float]) -> list[float]:
    """The places of a second R of the gap whose first one stands at ``first``."""
    far = {first + limit + step for limit in (0.0, *limits) for step in (-MS, 0.0, MS)}
    return sorted(second for second in {*seconds, *far} if first <= second <= seconds[-1])


def places(
    table: pd.DataFrame, limits: Collection[float] = (), moments: Collection[float] = (), *, all_gaps: bool = False
) -> list[pd.DataFrame]:
    """The table at each place. The R of one gap move, in each pair of their places, and those of the other gaps stand
    in the middle of their ranges. With ``all_gaps`` the gaps move together, over their whole seconds and ends."""
    found = gaps(table)
    seconds = [_seconds(table, gap, () if all_gaps else limits, () if all_gaps else moments) for gap in found]
    middle = {
        gap.rows: (gap.low if gap.high == math.inf else (gap.low + gap.high) / 2,) * len(gap.rows) for gap in found
    }

    def of(gap: Gap, own: list[float]) -> list[tuple[float, ...]]:
        if len(gap.rows) == 1:
            return [(second,) for second in own]
        assert len(gap.rows) == 2, "a made table has at most two R in a gap"
        return [(first, second) for first in own for second in _after(first, own, () if all_gaps else limits)]

    if all_gaps:
        whole = itertools.product(*(of(gap, own) for gap, own in zip(found, seconds, strict=True)))
        chosen: Iterable[dict] = [dict(zip([gap.rows for gap in found], at, strict=True)) for at in whole]
    else:
        chosen = [{**middle, gap.rows: at} for gap, own in zip(found, seconds, strict=True) for at in of(gap, own)]
    out = []
    for at in chosen:
        times = table["time_seconds"].copy()
        for rows, own in at.items():
            times.loc[list(rows)] = own
        out.append(table.assign(time_seconds=times))
    return out


def three_places(table: pd.DataFrame) -> list[pd.DataFrame]:
    """The three places of the alignment: each R at its earliest second, in the middle and at its latest."""
    found = gaps(table)
    out = []
    for share in (0.0, 0.5, 1.0):
        times = table["time_seconds"].copy()
        for gap in found:
            times.loc[list(gap.rows)] = gap.low + share * (gap.high - gap.low)
        out.append(table.assign(time_seconds=times))
    return out


@dataclass(frozen=True)
class Entry:
    """One function against the places. ``answers`` gives a table with one row for each thing that it answers. Its index
    names the match and the thing: an action, a frame, a window."""

    #: The functions of the library that the entry holds.
    holds: tuple[str, ...]
    answers: Callable[[pd.DataFrame], pd.DataFrame]
    #: The made tables by their kind.
    tables: dict[str, pd.DataFrame]
    #: The lengths of time that the function reads.
    limits: tuple[float, ...] = ()
    #: The seconds of the frames that it reads.
    moments: tuple[float, ...] = ()
    #: It takes a table of many matches, so one call gives the answers at all places.
    many: bool = True
    #: The rows are the actions, so the row of R is read apart.
    by_action: bool = True
    #: The words for "not known" in a column of the answers.
    marks: frozenset[str] = frozenset()
    #: A row with one open answer is left out as a whole.
    whole_rows: bool = False
    #: A row with one open answer loses its other answers too.
    open_rows_go: bool = False
    #: The places, where the function has its own.
    own_places: Callable[[pd.DataFrame], list[pd.DataFrame]] | None = None
    #: The outputs that are missing for R at any range; None for each of them.
    never_for_r: frozenset[str] | None = frozenset()
    #: The outputs that can be missing for R where each place gives one value: the price of the readings (spec 3.4.8).
    open_for_r: frozenset[str] = frozenset()
    #: The tables in which that price can meet each output, beside those of ``PRICED``.
    priced: frozenset[str] = frozenset()

    def at(self, table: pd.DataFrame, kind: str) -> list[pd.DataFrame]:
        if self.own_places is not None:
            return self.own_places(table)
        return places(table, self.limits, self.moments, all_gaps=kind == TWO_GAPS)

    def swept(self, table: pd.DataFrame, kind: str) -> list[pd.DataFrame]:
        """The answers at each place."""
        tables = self.at(table, kind)
        if not self.many:
            return [self.built(place) for place in tables]
        out = self.answers(pd.concat([t.assign(game_id=k) for k, t in enumerate(tables)], ignore_index=True))
        parts: dict[Any, pd.DataFrame] = {game: part.droplevel(0) for game, part in out.groupby(level=0, sort=False)}
        return [parts.get(k, out.iloc[:0].droplevel(0)) for k in range(len(tables))]

    def built(self, table: pd.DataFrame) -> pd.DataFrame:
        return self.answers(table).droplevel(0)


def _cell(value: object) -> object:
    """One form for each spelling of a value. A row that is not there and a missing value are both ``None``."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool | np.bool_ | int | np.integer | float | np.floating):
        number = float(value)
        return None if math.isnan(number) else round(number, 9) + 0.0
    return value if isinstance(value, tuple) else str(value)


def _cells(table: pd.DataFrame, index: pd.Index, columns: list[str], whole_rows: bool) -> dict[tuple, object]:
    assert table.index.is_unique, "each answer has one name"
    values = {
        c: [_cell(v) for v in table[c].astype(object)] if c in table.columns else [None] * len(table) for c in columns
    }
    if whole_rows:
        rows = dict(zip(table.index, zip(*values.values(), strict=True), strict=True))
        return {(i, "row"): rows.get(i) for i in index}
    at = {name: k for k, name in enumerate(table.index)}
    return {(i, c): values[c][at[i]] if i in at else None for i in index for c in columns}


@dataclass
class Verdict:
    """What the comparison found: the answers that break the rule, the open answers of the other rows and of R, and the
    outputs of which R has a value that each place gives."""

    faults: list[str]
    open_others: int
    open_own: int
    sure_own: set[str]


def compare(entry: Entry, table: pd.DataFrame, kind: str) -> Verdict:
    """The rule: an answer that each place gives is that answer, and another one is missing or is a mark."""
    built, swept = entry.built(table), entry.swept(table, kind)
    assert len(swept) > 1, "a table with no R has one place"
    index, columns = built.index, list(built.columns)
    for part in swept:
        index = index.union(part.index, sort=False)
        columns += [c for c in part.columns if c not in columns]
    own = set(table.loc[table[IS_R], "action_id"]) if entry.by_action else set()
    got = _cells(built, index, columns, entry.whole_rows)
    seen: dict[tuple, set] = {key: set() for key in got}
    for part in swept:
        for key, value in _cells(part, index, columns, entry.whole_rows).items():
            seen[key].add(value)
    names = ["row"] if entry.whole_rows else columns
    faults, n_open, sure_own = [], {True: 0, False: 0}, set()
    for i in index:
        mine = (i[0] if isinstance(i, tuple) else i) in own
        never = names if entry.never_for_r is None else entry.never_for_r
        known = [c for c in names if not (mine and c in never)]
        faults += [
            f"R {i}, {c}: {got[i, c]}, and it is never known" for c in names if c not in known and got[i, c] is not None
        ]
        open_row = any(len(seen[i, c]) > 1 for c in known)
        for c in known:
            value, true = got[i, c], seen[i, c]
            n_open[mine] += len(true) > 1
            if mine and len(true) == 1 and None not in true:
                sure_own.add(c)
            if len(true) > 1:
                right = value is None or value in entry.marks
            else:
                price = kind in PRICED or kind in entry.priced
                priced = price or (open_row and entry.open_rows_go) or (mine and c in entry.open_for_r)
                lost = value is None and priced
                right = {value} == true or lost or (value in entry.marks and (price or open_row))
            if not right:
                some = sorted(map(str, true))
                faults.append(f"{'R' if mine else 'row'} {i}, {c}: {value}, and the places give {some[:4]}")
    return Verdict(faults, n_open[False], n_open[True], sure_own)
