"""The SkillCorner events map (ADR-142): one match's dynamic event records in, the rows of ``events`` and
``events_skillcorner`` out.

The rules, each from the format spec and the rulings of the S3 fence table:

- One map for each form: a CSV value (form A) is a text, read as its column's kind (an empty cell is null; a flag is
  ``True`` or ``False``); a Parquet value (form C) has its column's type. A column has one kind in each form.
- Each record is a row (bar d). ``event_id`` is SkillCorner's own text id; ``copy_index`` is the record's place among
  the rows with its ``event_id``, in file order; ``sequence`` is the record's place in the file. ``type`` is
  ``event_type``; ``frame_id`` is ``frame_start``, as given.
- Time: ``time_start`` (the match clock, ``MM:SS.s``) less the nominal start of its period on that clock (0, 45, 90,
  105, 120 minutes; as SkillCorner tracking, ``zero_source`` ``match_clock``).
- Position: each record is in its acting team's attacking frame (the acting team attacks to positive x; spec §8.2), in
  centred metres, not clamped (§8.1). ``events`` is ``static_home_away``: each row of the away team is reflected,
  (x, y) -> (-x, -y); a row with no team has no position. ``events_skillcorner`` keeps ``x_start``, ``y_start``,
  ``x_end``, ``y_end`` as given, converts its other positions as ``events`` (C-384; a row with no team: none,
  C-390), and keeps the angles and direction codes that SkillCorner defines against the acting team's attack as given
  (C-388). A period with no direction does not change them: they need none (C-391).
- Left out (no row; ``left_out`` holds the record): no ``period`` (``no_period``), a period outside 1 to 5
  (``period_outside_domain``), no ``time_start`` (``no_time``), an ``event_type`` outside the held codes or none
  (``type_outside_domain``), an id with no integer form (``id_not_integer``). New content (a column that the declared
  columns do not know, with a value): the record keeps its rows, and a ``left_out`` row (``undeclared_field``) holds it
  whole.
- A damaged file stops the match with :class:`SkillcornerFileError`: a value that does not read as its kind, a record
  with no ``event_id``, a record of another match, a team that is not a team of the match.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import cast

from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text
from silly_kicks.ingest.report import LeftOutRows
from silly_kicks.ingest.schema import PERIOD_IDS, IdForm, Kind
from silly_kicks.ingest.skillcorner import _values as v
from silly_kicks.ingest.skillcorner._errors import SkillcornerFileError
from silly_kicks.ingest.skillcorner._event_paths import EVENT_PATHS
from silly_kicks.ingest.skillcorner._read import EVENTS_SOURCE
from silly_kicks.ingest.skillcorner._tables import (
    EVENT_TYPES,
    PROVIDER_EVENT_PATHS,
    REFLECTED_X_COLUMNS,
    REFLECTED_XY_COLUMNS,
)

__all__ = ["EventRows", "map_events"]

_CLOCK_COLUMNS = frozenset({"time_start", "time_end"})
"""The two times given as clock texts (``MM:SS.s``); ``duration`` is in seconds."""
_DECLARED = frozenset(name for name, *_ in EVENT_PATHS)
_REAL = re.compile(r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")
_FLAG = {"True": True, "False": False}


class _LeftOutError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _text_real(value: str) -> float:
    """A CSV real: a decimal number text (no ``nan``, no ``inf``)."""
    if _REAL.fullmatch(value) is None:
        raise ValueError(f"{value!r} is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value!r} is not a finite number")
    return number


def _seconds_us(value: object) -> int | None:
    seconds = v.real(value)
    return None if seconds is None else round(seconds * 1_000_000)


def _reader(name: str, kind: Kind, form: IdForm | None, is_text: bool) -> Callable[[object], object]:
    """The reader of one column in one form: a CSV text is first read as the JSON value of its kind."""
    if kind is Kind.ID:
        typed: Callable[[object], object] = v.text if form is IdForm.TEXT else integer_id_text
    elif kind is Kind.TIME:
        typed = v.clock_us if name in _CLOCK_COLUMNS else _seconds_us
    else:
        readers: dict[Kind, Callable[[object], object]] = {
            Kind.CODE: v.code,
            Kind.TEXT: v.text,
            Kind.FLAG: v.flag,
            Kind.REAL: v.real,
            Kind.COUNT: v.count,
            Kind.FRAME: v.count,
            Kind.PERIOD: v.count,
        }
        typed = readers[kind]
    if not is_text:
        return typed
    keep_text = kind in (Kind.ID, Kind.CODE, Kind.TEXT, Kind.COUNT, Kind.FRAME, Kind.PERIOD) or name in _CLOCK_COLUMNS

    def read_text(value: object) -> object:
        if value is None or value == "":
            return None
        if not isinstance(value, str):
            raise ValueError(f"{value!r} is not a CSV text")
        if kind is Kind.FLAG:
            if value not in _FLAG:
                raise ValueError(f"{value!r} is not True or False")
            return _FLAG[value]
        return typed(value if keep_text else _text_real(value))

    return read_text


def _readers(is_text: bool) -> dict[str, Callable[[object], object]]:
    return {name: _reader(name, kind, form, is_text) for name, kind, form, _ in EVENT_PATHS}


_READERS = {is_text: _readers(is_text) for is_text in (False, True)}


@dataclass
class EventRows:
    """The rows that the events map gives, and the facts that ``periods`` takes from them."""

    events: list[tuple[object, ...]] = field(default_factory=list)
    provider: list[tuple[object, ...]] = field(default_factory=list)
    period_end_us: dict[int, int] = field(default_factory=dict)
    records: int = 0


def _reflected(x: object, y: object, reflect: bool) -> tuple[object, object]:
    if not reflect:
        return x, y
    return (None if x is None else 0.0 - cast(float, x)), (None if y is None else 0.0 - cast(float, y))


def map_events(
    records: Iterable[tuple[int, Mapping[str, object]]],
    *,
    is_text: bool,
    game_id: str,
    home_team_id: str,
    away_team_id: str,
    period_zero_us: Mapping[int, int],
    left_out: LeftOutRows,
) -> EventRows:
    """Map the event records of one match (the module rules).

    Args:
        records: The event records with their index, in file order.
        is_text: ``True`` for a CSV file (form A), ``False`` for Parquet (form C).
        game_id: The match id (the match file's ``id``).
        home_team_id: The home team id.
        away_team_id: The away team id.
        period_zero_us: Each period's nominal start on the match clock, in µs.
        left_out: The match's ``left_out`` rows.

    Raises:
        SkillcornerFileError: for a damaged events file.
    """
    readers = _READERS[is_text]
    rows = EventRows()
    copies: Counter[str] = Counter()
    for index, record in records:
        rows.records += 1
        where = f"record {index}"

        def read(name: str, record: Mapping[str, object] = record, where: str = where) -> object:
            value = record.get(name)
            try:
                return readers[name](value)
            except IdNotIntegerError:
                raise _LeftOutError("id_not_integer") from None
            except ValueError:
                raise SkillcornerFileError(EVENTS_SOURCE, where, name, f"{value!r} does not read as its kind") from None

        try:
            event_id, period, timestamp, team_id, rest = _row(
                read, where, game_id, (home_team_id, away_team_id), period_zero_us
            )
            values = {name: read(name) for name, *_ in PROVIDER_EVENT_PATHS}
            frame_id = read("frame_start")
        except _LeftOutError as left:
            left_out.add(EVENTS_SOURCE, left.reason, index, dict(record))
            continue
        reflect = team_id == away_team_id
        for x_name, y_name in REFLECTED_XY_COLUMNS:  # no team: no frame, so no position, as ``events`` (C-390)
            values[x_name], values[y_name] = (
                (None, None) if team_id is None else _reflected(values[x_name], values[y_name], reflect)
            )
        for x_name in REFLECTED_X_COLUMNS:
            values[x_name] = None if team_id is None else _reflected(values[x_name], None, reflect)[0]
        x, y = _position(values["x_start"], values["y_start"], team_id, away_team_id)
        end_x, end_y = _position(values["x_end"], values["y_end"], team_id, away_team_id)
        copy_index = copies[event_id]
        copies[event_id] += 1
        key = (game_id, event_id, copy_index)
        rows.events.append((*key, index, period, timestamp, team_id, *rest, x, y, end_x, end_y, frame_id))
        rows.provider.append((*key, *(values[name] for name, *_ in PROVIDER_EVENT_PATHS)))
        if copy_index == 0:  # only a first copy sets its period's bounds, as in tracking (spec §7.3)
            rows.period_end_us[period] = max(rows.period_end_us.get(period, timestamp), timestamp)
        if any(name not in _DECLARED and value not in (None, "") for name, value in record.items()):
            left_out.add(EVENTS_SOURCE, "undeclared_field", index, dict(record))
    return rows


def _position(x: object, y: object, team_id: object, away_team_id: str) -> tuple[object, object]:
    """A row's position in the frame of ``events``: as given for the home team, reflected for the away team, none with
    no team (no frame)."""
    if team_id is None or x is None or y is None:
        return None, None
    return _reflected(x, y, team_id == away_team_id)


def _row(
    read: Callable[[str], object],
    where: str,
    game_id: str,
    team_ids: tuple[str, str],
    period_zero_us: Mapping[int, int],
) -> tuple[str, int, int, str | None, tuple[object, object]]:
    """The values of the ``events`` row that the left-out rules and the damage rules read, in their order."""
    period = read("period")
    if period is None:
        raise _LeftOutError("no_period")
    if period not in PERIOD_IDS:
        raise _LeftOutError("period_outside_domain")
    clock = read("time_start")
    if clock is None:
        raise _LeftOutError("no_time")
    type_code = read("event_type")
    if type_code not in EVENT_TYPES:  # another code, or none: new content
        raise _LeftOutError("type_outside_domain")
    event_id = read("event_id")
    if event_id is None:
        raise SkillcornerFileError(EVENTS_SOURCE, where, "event_id", "has no value")
    given_match = read("match_id")
    if given_match is not None and given_match != game_id:  # no match_id: nothing to check
        raise SkillcornerFileError(EVENTS_SOURCE, where, "match_id", f"{given_match!r} is another match")
    team_id = read("team_id")
    if team_id is not None and team_id not in team_ids:
        raise SkillcornerFileError(EVENTS_SOURCE, where, "team_id", f"{team_id!r} is not a team of the match")
    player_id = read("player_id")
    timestamp = cast(int, clock) - period_zero_us[cast(int, period)]
    return cast(str, event_id), cast(int, period), timestamp, cast("str | None", team_id), (player_id, type_code)
