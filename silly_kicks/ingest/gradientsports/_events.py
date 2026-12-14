"""The Gradient Sports events map (ADR-142): one match's event records in, the rows of ``events``,
``events_gradientsports`` and ``event_players_gradientsports`` out.

The rules, each from the format spec and the rulings of the S3 fence table:

- Each record is a row (bar d). ``event_id`` is ``<gameEventId>:<possessionEventId>``, or ``<gameEventId>:`` where
  ``possessionEventId`` is null; ``copy_index`` is the record's place among the rows with its ``event_id``, in file
  order; ``sequence`` is the record's place in the file. ``type`` is ``possessionEventType``, else ``gameEventType``.
  ``team_id`` and ``player_id`` are ``gameEvents.teamId`` and ``gameEvents.playerId``, as given.
- Period: ``gameEvents.period``. The shoot-out rule of the released converter (``spadl.gradientsports``
  ``_split_shootout``, ADR-138): the records of the largest period after the ``END`` game event with the latest
  ``startTime`` are period 5. ``events_gradientsports`` keeps the provider's period. The released converter nulls a
  ball equal to the ``END`` ball on these records; here period 5 has no direction, so none of its rows has a position,
  and that rule holds with no branch of its own (C-390).
- Time: ``eventTime`` less the period's zero (``_period_anchors``, ADR-133): the ``startTime`` of the period's kickoff
  game event (``FIRSTKICKOFF`` ... ``FOURTHKICKOFF``; the earliest), and for period 5 the first ``startTime`` of its
  records, moved or given as period 5. A record before its zero keeps its row with a negative ``timestamp``. A period
  of 1 to 4 with a row and no kickoff game event is a damaged events file: none of its records has a time.
- Position: the ``ball`` object (at most one; more is a damaged file) in the frame of GS tracking. The map keeps it
  as given; :func:`orient_event_rows` then orients it by the FINAL direction of its period, the ``periods`` row after
  the keeper anchor of ADR-035, as ``tracking`` (C-390): one period has one direction in every table. A period whose
  final row has no direction (the shoot-out; no flag and no keeper) has no position. The player lists of a record are
  rows of ``event_players_gradientsports`` (``side`` the provider's list, as given) with their positions oriented as
  the record's. No check reads the keepers of the event records' lists (C-377). ``events_gradientsports`` keeps the
  ball as given.
- Left out (no row; ``left_out`` holds the record): no period (``no_period``), a period outside 1 to 5
  (``period_outside_domain``), no ``eventTime`` (``no_time``), a type outside the held codes or none
  (``type_outside_domain``), an id with no integer form (``id_not_integer``). New content (a field that the declared
  structure does not know): the record keeps its rows, and a ``left_out`` row (``undeclared_field``) holds it whole.
- A damaged file stops the match with :class:`GradientsportsFileError`: a value that does not read as its kind, a
  record with no ``gameEventId``, a record of another match, a team that is not a team of the match.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from silly_kicks.ingest._anchor import oriented
from silly_kicks.ingest._json_fields import FieldReader, undeclared
from silly_kicks.ingest._json_values import clock_us
from silly_kicks.ingest._provider_paths import EventPath, flatten
from silly_kicks.ingest.gradientsports import _values as v
from silly_kicks.ingest.gradientsports._errors import GradientsportsFileError
from silly_kicks.ingest.gradientsports._event_paths import EVENT_PATHS, EVENT_PLAYER_PATHS
from silly_kicks.ingest.gradientsports._read import EVENTS_SOURCE
from silly_kicks.ingest.gradientsports._tables import (
    ATTACKING_DIRECTION_PATH,
    EVENT_PLAYERS_GRADIENTSPORTS,
    EVENT_TYPES,
    PLAYER_LIST_SIDES,
    PROVIDER_EVENT_PATHS,
)
from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text
from silly_kicks.ingest.report import LeftOutRows
from silly_kicks.ingest.schema import EVENTS, PERIOD_IDS, IdForm, Kind

__all__ = ["DECLARED_EVENT", "SHOOTOUT_PERIOD", "EventRows", "map_events", "orient_event_rows"]

SHOOTOUT_PERIOD = 5
"""The shoot-out's period, as ``spadl._goals.SHOOTOUT_PERIOD`` (ADR-138)."""

_KICKOFF = {1: "FIRSTKICKOFF", 2: "SECONDKICKOFF", 3: "THIRDKICKOFF", 4: "FOURTHKICKOFF"}
_END = "END"
_BALL = "ball"
_BALL_PREFIX = "ball[]."
_CLOCK_TEXT_PATHS = frozenset({"gameEvents.startFormattedGameClock", "possessionEvents.formattedGameClock"})
"""The two clocks given as text (``MM:SS``): read by the clock reader, as a span."""
_CHILD_LISTS = frozenset({_BALL, *(name for _, name in PLAYER_LIST_SIDES)})
_MISSING_TEXT: Mapping[str, str] = {ATTACKING_DIRECTION_PATH: "nan"}
"""The text that a path gives for a missing value (C-389): it reads as null. ``teamAttackingDirection`` gives ``nan``
on each record with no acting team (``gameEvents.homeTeam`` null)."""


_EVENT_PERIOD, _EVENT_X, _EVENT_Y = (EVENTS.schema.get_field_index(name) for name in ("period_id", "x", "y"))
_PLAYER_X, _PLAYER_Y = (EVENT_PLAYERS_GRADIENTSPORTS.schema.get_field_index(name) for name in ("x", "y"))


def _declared() -> dict[str, object]:
    declared: dict[str, Any] = {}
    for name, *_ in EVENT_PATHS:
        if name.startswith(_BALL_PREFIX):
            declared.setdefault(_BALL, [{}])[0][name[len(_BALL_PREFIX) :]] = None
            continue
        node = declared
        *parents, leaf = name.split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = None
    item = {name: None for name, *_ in EVENT_PLAYER_PATHS}
    for _, name in PLAYER_LIST_SIDES:
        declared[name] = [item]
    return declared


DECLARED_EVENT: Mapping[str, object] = _declared()
"""The declared structure of one GS event record, built from the declared paths."""


def _reader(kind: Kind, form: IdForm | None, name: str) -> Callable[[object], object]:
    if name in _MISSING_TEXT:
        missing, read = _MISSING_TEXT[name], v.code
        return lambda value: None if value == missing else read(value)
    if name in _CLOCK_TEXT_PATHS:
        return clock_us
    if kind is Kind.ID:
        return integer_id_text
    readers: dict[Kind, Callable[[object], object]] = {
        Kind.CODE: v.code,
        Kind.TEXT: v.text,
        Kind.FLAG: v.flag,
        Kind.REAL: v.real,
        Kind.COUNT: v.count,
        Kind.PERIOD: v.count,
        Kind.TIME: v.seconds_us,
    }
    return readers[kind]


def _readers(paths: Sequence[EventPath]) -> tuple[tuple[str, Callable[[object], object]], ...]:
    return tuple((name, _reader(kind, form, name)) for name, kind, form, _ in paths)


_EVENT_READERS = _readers(PROVIDER_EVENT_PATHS)
_PLAYER_READERS = _readers(EVENT_PLAYER_PATHS)

_FIELDS = FieldReader(GradientsportsFileError)


class _LeftOutError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _value(read: Callable[[object], object], value: object, record: str, name: str) -> object:
    """``read(value)``; an id with no integer form leaves the record out, another value that does not read is damage."""
    try:
        return read(value)
    except IdNotIntegerError:
        raise _LeftOutError("id_not_integer") from None
    except ValueError:
        raise GradientsportsFileError(EVENTS_SOURCE, record, name, f"{value!r} does not read as its kind") from None


def _sub(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _ball(raw: Mapping[str, object], record: str) -> Mapping[str, object]:
    items = _FIELDS.list(raw.get(_BALL), EVENTS_SOURCE, record, _BALL)
    if len(items) > 1:
        raise GradientsportsFileError(EVENTS_SOURCE, record, _BALL, f"holds {len(items)} balls: one per record")
    return _FIELDS.object(items[0], EVENTS_SOURCE, record, "ball[0]") if items else {}


def _position(x: object, y: object, direction: bool | None) -> tuple[object, object]:
    """A given position oriented by its period's final direction; with no direction, no position."""
    if direction is None or x is None or y is None:
        return None, None
    return oriented(cast(float, x), cast(float, y), direction)


@dataclass
class _Shootout:
    """The released shoot-out rule (ADR-138), read before the rows: the records that it moves to period 5."""

    records: frozenset[int] = frozenset()


@dataclass
class EventRows:
    """The rows that the events map gives, and the facts that ``periods`` takes from them."""

    events: list[tuple[object, ...]] = field(default_factory=list)
    """The ``events`` rows, with the ball as given: :func:`orient_event_rows` orients them."""
    provider: list[tuple[object, ...]] = field(default_factory=list)
    players: list[tuple[object, ...]] = field(default_factory=list)
    """The ``event_players_gradientsports`` rows, positions as given: :func:`orient_event_rows` orients them."""
    player_periods: list[int] = field(default_factory=list)
    """The period of each row of :attr:`players` (its record's period)."""
    player_source_periods: list[int] = field(default_factory=list)
    """The provider's period of each row of :attr:`players`: for a shoot-out record, the period it was moved from."""
    shootout_source: int | None = None
    """The provider's period of the shoot-out records moved to period 5; ``None`` with none moved."""
    period_end_us: dict[int, int] = field(default_factory=dict)
    zero_source: dict[int, str] = field(default_factory=dict)
    records: int = 0


def _period(raw: Mapping[str, object], record: str) -> object:
    return _FIELDS.read(v.count, _sub(raw.get("gameEvents")).get("period"), EVENTS_SOURCE, record, "gameEvents.period")


def _start_time(raw: Mapping[str, object], record: str) -> int | None:
    return _FIELDS.read(v.seconds_us, raw.get("startTime"), EVENTS_SOURCE, record, "startTime")


def _shootout(records: Sequence[Mapping[str, object]]) -> _Shootout:
    periods = [_period(raw, f"record {i}") for i, raw in enumerate(records)]
    held = [p for p in periods if isinstance(p, int) and p in PERIOD_IDS]
    if not held:
        return _Shootout()
    last = max(held)
    end: tuple[int, int] | None = None  # (start time, record index) of the END with the latest start time
    for i, (raw, period) in enumerate(zip(records, periods, strict=True)):
        if period != last or _sub(raw.get("gameEvents")).get("gameEventType") != _END:
            continue
        start = _start_time(raw, f"record {i}")
        if start is not None and (end is None or start > end[0]):  # the first of equal latest starts, as argmax
            end = (start, i)
    if end is None:
        return _Shootout()
    after = frozenset(
        i
        for i, (raw, period) in enumerate(zip(records, periods, strict=True))
        if period == last and (start := _start_time(raw, f"record {i}")) is not None and start > end[0]
    )
    return _Shootout(after)


def _zeros(records: Sequence[Mapping[str, object]], shootout: _Shootout) -> dict[int, int]:
    """Each period's zero in video time (µs): its earliest kickoff ``startTime``; period 5: the first ``startTime`` of
    its rows, moved by the shoot-out rule or given as period 5 (as the released ``_period_anchors``; C-393)."""
    zeros: dict[int, int] = {}
    for i, raw in enumerate(records):
        record = f"record {i}"
        start = _start_time(raw, record)
        if start is None:
            continue
        period = _period(raw, record)
        if i in shootout.records or period == SHOOTOUT_PERIOD:
            zeros[SHOOTOUT_PERIOD] = min(zeros.get(SHOOTOUT_PERIOD, start), start)
            continue
        if isinstance(period, int) and _sub(raw.get("gameEvents")).get("gameEventType") == _KICKOFF.get(period):
            zeros[period] = min(zeros.get(period, start), start)
    return zeros


def map_events(
    records: Sequence[Mapping[str, object]],
    *,
    game_id: str,
    team_ids: tuple[str, str],
    left_out: LeftOutRows,
) -> EventRows:
    """Map the event records of one match (the module rules).

    Args:
        records: The event records, in file order.
        game_id: The match id (``metadata.game_id``).
        team_ids: The home and away team ids.
        left_out: The match's ``left_out`` rows.

    Raises:
        GradientsportsFileError: for a damaged events file.
    """
    shootout = _shootout(records)
    zeros = _zeros(records, shootout)
    rows = EventRows(records=len(records))
    copies: Counter[str] = Counter()
    for index, raw in enumerate(records):
        try:
            _Record(raw, index, game_id, team_ids, shootout, zeros).add(rows, copies)
        except _LeftOutError as left:
            left_out.add(EVENTS_SOURCE, left.reason, index, raw)
            continue
        if undeclared(raw, DECLARED_EVENT):
            left_out.add(EVENTS_SOURCE, "undeclared_field", index, raw)
    return rows


class _Record:
    """One event record: its rows, or the reason that leaves it out."""

    def __init__(
        self,
        raw: Mapping[str, object],
        index: int,
        game_id: str,
        team_ids: tuple[str, str],
        shootout: _Shootout,
        zeros: Mapping[int, int],
    ) -> None:
        self.raw = raw
        self.index = index
        self.where = f"record {index}"
        self.game_id = game_id
        self.team_ids = team_ids
        self.shootout = shootout
        self.zeros = zeros

    def _read(self, read: Callable[[object], object], value: object, name: str) -> object:
        return _value(read, value, self.where, name)

    def add(self, rows: EventRows, copies: Counter[str]) -> None:
        leaves: dict[str, object] = {}
        lists: dict[str, object] = {}
        flatten(self.raw, "", leaves, lists, _CHILD_LISTS)
        period, source = self._period(leaves)
        event_us = self._read(v.seconds_us, leaves.get("eventTime"), "eventTime")
        if event_us is None:
            raise _LeftOutError("no_time")
        name = "possessionEvents.possessionEventType"
        given = self._read(v.code, leaves.get(name), name)
        type_code = given or self._read(v.code, leaves.get("gameEvents.gameEventType"), "gameEvents.gameEventType")
        if type_code not in EVENT_TYPES:  # another code, or none: new content
            raise _LeftOutError("type_outside_domain")
        event_id = self._event_id(leaves)
        team_id = self._read(integer_id_text, leaves.get("gameEvents.teamId"), "gameEvents.teamId")
        player_id = self._read(integer_id_text, leaves.get("gameEvents.playerId"), "gameEvents.playerId")
        ball = _ball(self.raw, self.where)
        values = {**leaves, **{f"{_BALL_PREFIX}{name}": value for name, value in ball.items()}}
        provider = [self._read(read, values.get(name), name) for name, read in _EVENT_READERS]
        players = self._players(lists)
        if team_id is not None and team_id not in self.team_ids:
            raise GradientsportsFileError(EVENTS_SOURCE, self.where, "gameEvents.teamId", f"{team_id!r} is no team")
        zero = self.zeros.get(period)
        if zero is None:
            raise GradientsportsFileError(
                EVENTS_SOURCE, self.where, "gameEvents.period", f"period {period} has no kickoff game event"
            )
        timestamp = cast(int, event_us) - zero
        x, y = self._read(v.real, ball.get("x"), "ball[].x"), self._read(v.real, ball.get("y"), "ball[].y")
        copy_index = copies[event_id]
        copies[event_id] += 1
        key = (self.game_id, event_id, copy_index)
        rows.events.append((*key, self.index, period, timestamp, team_id, player_id, type_code, x, y, None, None, None))
        rows.provider.append((*key, *provider))
        rows.players.extend((*key, *row) for row in players)
        rows.player_periods.extend(period for _ in players)
        rows.player_source_periods.extend(source for _ in players)
        if period != source:  # a shoot-out record, moved from the provider's period
            rows.shootout_source = source
        if copy_index == 0:  # only a first copy sets its period's bounds, as in tracking (spec §7.3)
            rows.period_end_us[period] = max(rows.period_end_us.get(period, timestamp), timestamp)
            rows.zero_source[period] = "first_event" if period == SHOOTOUT_PERIOD else "kickoff"

    def _period(self, leaves: Mapping[str, object]) -> tuple[int, int]:
        """The record's period and the provider's period (they differ for a shoot-out record, moved to period 5)."""
        given = self._read(v.count, leaves.get("gameEvents.period"), "gameEvents.period")
        if given is None:
            raise _LeftOutError("no_period")
        if given not in PERIOD_IDS:
            raise _LeftOutError("period_outside_domain")
        source = cast(int, given)
        return (SHOOTOUT_PERIOD if self.index in self.shootout.records else source), source

    def _event_id(self, leaves: Mapping[str, object]) -> str:
        game_event = leaves.get("gameEventId")
        if game_event is None:
            raise GradientsportsFileError(EVENTS_SOURCE, self.where, "gameEventId", "has no value")
        given_match = self._read(integer_id_text, leaves.get("gameId"), "gameId")
        if given_match is not None and given_match != self.game_id:  # no gameId: nothing to check
            raise GradientsportsFileError(EVENTS_SOURCE, self.where, "gameId", f"{given_match!r} is another match")
        possession = self._read(integer_id_text, leaves.get("possessionEventId"), "possessionEventId")
        return f"{self._read(integer_id_text, game_event, 'gameEventId')}:{possession or ''}"

    def _players(self, lists: Mapping[str, object]) -> list[tuple[object, ...]]:
        rows: list[tuple[object, ...]] = []
        for side, name in PLAYER_LIST_SIDES:
            for i, item in enumerate(_FIELDS.list(lists.get(name), EVENTS_SOURCE, self.where, name)):
                where = f"{name}[{i}]"
                player = _FIELDS.object(item, EVENTS_SOURCE, self.where, where)
                values = {path: self._read(read, player.get(path), f"{where}.{path}") for path, read in _PLAYER_READERS}
                rows.append((side, i, *(values[path] for path, _ in _PLAYER_READERS)))
        return rows


def orient_event_rows(
    rows: EventRows, directions: Mapping[int, bool | None]
) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    """The ``events`` and ``event_players_gradientsports`` rows with each position oriented by the final direction of
    its period (``periods.home_attacks_right`` after the keeper anchor; C-390); a period with no direction: no
    position.

    Args:
        rows: The rows of :func:`map_events`, positions as given.
        directions: Each period's final direction, by period id.
    """
    events = []
    for row in rows.events:
        values = list(row)
        direction = directions.get(cast(int, values[_EVENT_PERIOD]))
        values[_EVENT_X], values[_EVENT_Y] = _position(values[_EVENT_X], values[_EVENT_Y], direction)
        events.append(tuple(values))
    players = []
    for row, period in zip(rows.players, rows.player_periods, strict=True):
        values = list(row)
        values[_PLAYER_X], values[_PLAYER_Y] = _position(values[_PLAYER_X], values[_PLAYER_Y], directions.get(period))
        players.append(tuple(values))
    return events, players
