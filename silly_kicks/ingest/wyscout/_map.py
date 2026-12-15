"""The Wyscout v2 map (ADR-142): the parsed records of one competition's files and the shared files in; one match's
typed tables, checked, and its report out. Pure: no I/O (the reads are in :mod:`silly_kicks.ingest.wyscout._read`).

The rules:

- The pair: the set of event ``matchId`` values equals the set of match ``wyId`` values. An event of a match that the
  matches file does not hold, and a held match with no event, each are a damaged pair (held: 0 and 0 on the full
  public set).
- Each event record is a row of ``events`` (bar the left-out reasons below). ``event_id`` is ``id``; ``copy_index``
  is the record's place among the rows of its match with its ``event_id``, in file order; ``sequence`` is the
  record's place among its match's records, in file order (held: the file order is time order). ``type`` is the code
  pair ``<eventId>/<subEventId>``, and ``<eventId>`` where the file gives the empty text for ``subEventId`` (each held
  offside). ``player_id`` is null where the file gives 0.
- Period: ``matchPeriod`` by :data:`~silly_kicks.ingest.wyscout._tables.PERIOD_CODES`. Time: ``eventSec`` (seconds
  from the start of the period) as µs, read from the exact decimal of its JSON text, rounded half to even where it is
  not a whole µs; the zero is the provider's period clock. A period's end is its last event time.
- Position: ``positions[0]`` is the start, ``positions[1]`` the end (null where the record gives one position).
  The source is 0 to 100 on each axis, y down, in the frame of the acting team: it is scaled to the assumed 105 x 68
  pitch and centred, y negated (ADR-142 point 6), with no clip; each row of the away team is reflected, (x, y) to
  (-x, -y), to the frame where the home team attacks +x (``static_home_away``). A row with no team has no position.
  A slot of :data:`~silly_kicks.ingest.wyscout._tables.PLACEHOLDER_SLOTS` is no position, by its code pair only:
  its ``events`` row has a null start or end, and ``events_wyscout`` keeps the two given numbers.
- Each text of the matches file and of each shared file (players, teams, competitions, coaches, referees): the
  provider escaped each non-ASCII character a second time, so the text holds ``\\uXXXX`` as six characters. Each
  such escape reads as its character, a surrogate pair as one character; a lone surrogate is a damaged file.
  A backslash in any other form stays as given. The two event labels (``eventName``,
  ``subEventName``) are a fixed list of English labels and stay as given. A code field of these files (``status``,
  ``duration``, ``side``, ``ownGoals``, ``type``, the area ``alpha2code`` and ``alpha3code``, ``role.code2`` and
  ``role.code3``, the referee ``role``) is read as given, with no decoding.
- Periods: a Wyscout period has no direction of its own (each row is in its team's frame), as StatsBomb:
  ``home_attacks_right`` and ``direction_source`` are null, and the report counts no unoriented period.
- People: a coach or referee that the match record names by an id with no record in the file read (or with no
  file: ``coaches.json`` and ``referees.json`` are optional) has a ``persons`` row with the id and no
  name; ``coachId`` 0 gives no person row. A bench player with no record in the players file is held in
  ``players_wyscout`` only, with no ``players`` row: nothing in the files decides its keeper flag.
  ``is_goalkeeper`` is the players file's ``role.code2`` ``GK``, the player's main role. A person that a
  match record gives twice has one ``persons`` row, from its first item; each later item is in ``left_out``
  (``key_held_twice``, source ``wyscout_match_person``). A referee with two roles: the first item in the file
  order of ``referees``. A coach of both teams: the home team's item, then the away team's (not the file order of
  ``teamsData``).
- Left out (no row; ``left_out`` holds the record): no ``matchPeriod`` (``no_period``), a code outside the map
  (``period_outside_domain``), no ``eventSec`` (``no_time``), a code pair outside the list or no ``eventId``
  (``type_outside_domain``), an id with no integer form (``id_not_integer``). New content (a field that the declared
  structure does not know): the record keeps its rows, and a ``left_out`` row (``undeclared_field``) holds it whole.
- A damaged file stops the read with :class:`WyscoutFileError`: a value that does not read as its kind, a record with
  no key value, a team of an event that is not a team of its match, a team or a competition that the files do not
  hold (a player, coach or referee with no record is no damage: see People), a ``date`` whose instant is not
  ``dateutc``, a ``duration`` whose periods are not the periods of the match's events, an id held twice in a shared
  file.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_EVEN, Decimal
from typing import TypeVar

import pyarrow as pa

from silly_kicks.ingest._instants import EPOCH
from silly_kicks.ingest._json_fields import FieldReader, undeclared
from silly_kicks.ingest._json_values import code, count, day, flag, text
from silly_kicks.ingest.checks import check_tables
from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text
from silly_kicks.ingest.report import IngestReport, LeftOutRows, MatchTables
from silly_kicks.ingest.schema import (
    EVENTS,
    LEFT_OUT,
    METADATA,
    OFFICIALS_TRACKING,
    PERIODS,
    PERSONS,
    PLAYERS,
    SCHEMA_VERSION,
    TEAMS,
    TRACKING,
    TRACKING_ABSENT,
    TRACKING_REPEATS,
    TRACKING_UNIDENTIFIED,
    TableSchema,
)
from silly_kicks.ingest.wyscout._errors import WyscoutFileError
from silly_kicks.ingest.wyscout._read import (
    COACHES_SOURCE,
    COMPETITIONS_SOURCE,
    EVENTS_SOURCE,
    MATCHES_SOURCE,
    PLAYERS_SOURCE,
    REFEREES_SOURCE,
    TEAMS_SOURCE,
)
from silly_kicks.ingest.wyscout._tables import (
    DURATION_COLUMN,
    DURATION_PERIODS,
    EVENT_TYPES,
    EVENTS_WYSCOUT,
    EVENTS_WYSCOUT_TAGS,
    MATCH_INFORMATION_WYSCOUT,
    PERIOD_CODES,
    PERSONS_WYSCOUT,
    PLACEHOLDER_SLOTS,
    PLAYERS_WYSCOUT,
    SUBSTITUTIONS_WYSCOUT,
    TEAMS_WYSCOUT,
)

__all__ = [
    "DECLARED_COMPETITION",
    "DECLARED_EVENT",
    "DECLARED_MATCH",
    "DECLARED_PERSON",
    "DECLARED_PLAYER",
    "DECLARED_TEAM",
    "PITCH_LENGTH",
    "PITCH_WIDTH",
    "Prepared",
    "map_match",
    "prepare",
    "selected_places",
    "to_cdf",
]

PROVIDER = "wyscout"
PERSON_SOURCE = "wyscout_match_person"
"""The ``left_out`` source of a person item of a match record (a team's ``coachId``, a ``referees`` item) whose
``persons`` key an earlier item of the match holds. Its ``record_index`` is the item's place among the match's
people: 0 the home coach, 1 the away coach, 2 + i the ``referees`` item i."""
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
WY_SCALE = 100.0
"""The source scale: 0 to 100 on each axis (the share of the pitch)."""

_SHOWN = 10
"""The most ids that an error message names (a bounded count)."""
_T = TypeVar("_T")

_AREA: dict[str, object] = {"id": None, "alpha2code": None, "alpha3code": None, "name": None}
_STATS = {"playerId": None, "goals": None, "ownGoals": None, "assists": None, "yellowCards": None, "redCards": None}

DECLARED_MATCH: dict[str, object] = {
    "wyId": None,
    "competitionId": None,
    "seasonId": None,
    "roundId": None,
    "gameweek": None,
    "groupName": None,
    "label": None,
    "venue": None,
    "status": None,
    "winner": None,
    "duration": None,
    "date": None,
    "dateutc": None,
    "referees": [{"refereeId": None, "role": None}],
    "teamsData": None,  # an object keyed by team id: each value is checked against DECLARED_TEAM_DATA
}
"""The declared structure of a match record (the step-1 paths)."""

DECLARED_TEAM_DATA: dict[str, object] = {
    "teamId": None,
    "side": None,
    "score": None,
    "scoreHT": None,
    "scoreET": None,
    "scoreP": None,
    "hasFormation": None,
    "coachId": None,
    "formation": {
        "lineup": [_STATS],
        "bench": [_STATS],
        "substitutions": [{"playerIn": None, "playerOut": None, "minute": None, "assists": None}],
    },
}
"""The declared structure of one value of a match record's ``teamsData``."""

DECLARED_EVENT: dict[str, object] = {
    "id": None,
    "matchId": None,
    "matchPeriod": None,
    "eventSec": None,
    "teamId": None,
    "playerId": None,
    "eventId": None,
    "subEventId": None,
    "eventName": None,
    "subEventName": None,
    "positions": [{"x": None, "y": None}],
    "tags": [{"id": None}],
}
"""The declared structure of an event record."""

DECLARED_PLAYER: dict[str, object] = {
    "wyId": None,
    "shortName": None,
    "firstName": None,
    "middleName": None,
    "lastName": None,
    "role": {"code2": None, "code3": None, "name": None},
    "birthDate": None,
    "birthArea": _AREA,
    "passportArea": _AREA,
    "height": None,
    "weight": None,
    "foot": None,
    "currentTeamId": None,
    "currentNationalTeamId": None,
}
"""The declared structure of a players file record."""

DECLARED_TEAM: dict[str, object] = {
    "wyId": None,
    "name": None,
    "officialName": None,
    "city": None,
    "type": None,
    "area": _AREA,
}
"""The declared structure of a teams file record."""

DECLARED_COMPETITION: dict[str, object] = {"wyId": None, "name": None, "format": None, "type": None, "area": _AREA}
"""The declared structure of a competitions file record."""

DECLARED_PERSON: dict[str, object] = {
    "wyId": None,
    "shortName": None,
    "firstName": None,
    "middleName": None,
    "lastName": None,
    "birthDate": None,
    "birthArea": _AREA,
    "passportArea": _AREA,
    "currentTeamId": None,
}
"""The declared structure of a coaches or referees file record."""

_fields = FieldReader(WyscoutFileError)

# ------------------------------------------------------------------------------------------------- value readers


def _id(value: object) -> str | None:
    """An id in its integer form; the text ``null`` is null. A number of the events file that the reader read as an
    exact decimal (``10.0``) is an id by the rule of each adapter: a whole number below 2**53 reads as its integer."""
    if value == "null":
        return None
    return integer_id_text(float(value) if isinstance(value, Decimal) else value)


def _named_id(value: object) -> str | None:
    """An id in its integer form, null where the file gives 0 or the text ``null``: a 0 names nothing."""
    found = _id(value)
    return None if found == "0" else found


def _stat(value: object) -> int | None:
    """A lineup or substitution count given as text: digits as the count, the text ``null`` as null."""
    return None if value == "null" else count(value)


def _minute(value: object) -> int | None:
    """A card field: the minute of the card; ``"0"``, the file's code for no card, reads as null."""
    found = _stat(value)
    return None if found == 0 else found


# A lowercase ``u`` only, as JSON writes an escape; the hex digits in either case.
_ESCAPE = re.compile(r"\\u([dD][89abAB][0-9a-fA-F]{2})\\u([dD][c-fC-F][0-9a-fA-F]{2})|\\u([0-9a-fA-F]{4})")


def _unescaped(match: re.Match[str]) -> str:
    high, low, single = match.groups()
    if high is not None:
        return chr(0x10000 + ((int(high, 16) - 0xD800) << 10) + (int(low, 16) - 0xDC00))
    point = int(single, 16)
    if 0xD800 <= point <= 0xDFFF:
        raise ValueError(f"{match.group(0)!r} is a lone surrogate escape")
    return chr(point)


def _decoded_text(value: object) -> str | None:
    """A text of the matches file or of a shared file: each ``\\uXXXX`` (six characters, a second escape at the
    source) reads as its character, a surrogate pair as one character; a lone surrogate raises ``ValueError``."""
    found = text(value)
    return None if found is None else _ESCAPE.sub(_unescaped, found)


def _given_text(value: object) -> str | None:
    """A text of a shared file (:func:`_decoded_text`); the empty text and the text ``null`` are null."""
    found = _decoded_text(value)
    return None if found == "null" else found


def _size(value: object) -> float | None:
    """A height or a weight: a size of 0 is null."""
    found = _exact_real(value)
    return None if found == 0.0 else found


def _exact_real(value: object) -> float | None:
    """A JSON number as a real: an integer, or a decimal of the events file (read exact by the reader), or a float."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{value!r} is not a number")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{value!r} is not a finite number")
    found = float(value)
    if found != found or found in (float("inf"), float("-inf")):
        raise ValueError(f"{value!r} is not a finite number")
    return found


def seconds_us(value: object) -> int | None:
    """Seconds as whole µs, from the exact decimal of the JSON text, rounded half to even.

    Examples:
        >>> seconds_us(Decimal("2.0257")), seconds_us(3), seconds_us(Decimal("0.0000005")), seconds_us(None)
        (2025700, 3000000, 0, None)
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ValueError(f"{value!r} is not an exact number of seconds")
    exact = Decimal(value)
    if not exact.is_finite():
        raise ValueError(f"{value!r} is not a finite number")
    return int((exact * 1_000_000).quantize(Decimal(1), rounding=ROUND_HALF_EVEN))


_DATEUTC = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2}) ([0-9]{2}):([0-9]{2}):([0-9]{2})")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_DATE = re.compile(
    rf"({'|'.join(_MONTHS)}) ([0-9]{{1,2}}), ([0-9]{{4}}) at ([0-9]{{1,2}}):([0-9]{{2}}):([0-9]{{2}}) (AM|PM) "
    r"GMT(?:([+-])([0-9]{1,2})(?::?([0-9]{2}))?)?"
)


def _dateutc(value: object) -> datetime | None:
    """``dateutc``: ``YYYY-MM-DD HH:MM:SS``, read as a UTC instant (by the field name and the ``date`` check)."""
    if value is None:
        return None
    found = _DATEUTC.fullmatch(value) if isinstance(value, str) else None
    if found is None:
        raise ValueError(f"{value!r} is not a date and time YYYY-MM-DD HH:MM:SS")
    return datetime(*(int(part) for part in found.groups()), tzinfo=timezone.utc)


def _local_date(value: object) -> tuple[datetime, str] | None:
    """``date``: ``<Month> <d>, <yyyy> at <h>:<mm>:<ss> <AM/PM> GMT+<h>``, read as its UTC instant and its offset text.

    Examples:
        >>> instant, offset = _local_date("May 20, 2018 at 8:45:00 PM GMT+2")
        >>> instant.isoformat(), offset
        ('2018-05-20T18:45:00+00:00', '+02:00')
    """
    if value is None:
        return None
    found = _DATE.fullmatch(value) if isinstance(value, str) else None
    if found is None:
        raise ValueError(f"{value!r} is not a date text of the matches file")
    month, mday, year, hour, minute, second, half, sign, off_h, off_m = found.groups()
    hour_24 = int(hour) % 12 + (12 if half == "PM" else 0)
    if not 1 <= int(hour) <= 12:
        raise ValueError(f"{value!r} has an hour outside 1 to 12")
    offset = timedelta(hours=int(off_h or 0), minutes=int(off_m or 0)) * (-1 if sign == "-" else 1)
    local = datetime(int(year), _MONTHS.index(month) + 1, int(mday), hour_24, int(minute), int(second))
    total = int(offset.total_seconds()) // 60
    offset_text = f"{'-' if total < 0 else '+'}{abs(total) // 60:02d}:{abs(total) % 60:02d}"
    return (local - offset).replace(tzinfo=timezone.utc), offset_text


def to_cdf(x: float, y: float) -> tuple[float, float]:
    """A Wyscout position (0 to 100 on each axis, origin top left, y down) in CDF metres on the assumed 105 x 68 pitch.

    Examples:
        >>> to_cdf(50.0, 50.0), to_cdf(100.0, 0.0)
        ((0.0, 0.0), (52.5, 34.0))
    """
    return x * (PITCH_LENGTH / WY_SCALE) - PITCH_LENGTH / 2, PITCH_WIDTH / 2 - y * (PITCH_WIDTH / WY_SCALE)


def _oriented(x: float, y: float, reflect: bool) -> tuple[float, float]:
    cx, cy = to_cdf(x, y)
    return (0.0 - cx, 0.0 - cy) if reflect else (cx, cy)  # 0.0 - 0.0 is 0.0, never -0.0


def _plain(value: object) -> object:
    """An event record with each exact decimal of the reader as a float, for ``left_out``'s JSON text.

    The reader reads a number with a fraction as its exact decimal; its float is the number that a JSON reader of the
    file gives, and its JSON text is the file's text where that text is the float's shortest form (each held
    ``eventSec``).

    Examples:
        >>> _plain({"eventSec": Decimal("2.0257"), "tags": [{"id": 1801}]})
        {'eventSec': 2.0257, 'tags': [{'id': 1801}]}
    """
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return float(value) if isinstance(value, Decimal) else value


def _plain_record(raw: Mapping[str, object]) -> dict[str, object]:
    """An event record for ``left_out``: :func:`_plain` of each value."""
    return {key: _plain(item) for key, item in raw.items()}


def _shown(ids: Sequence[str]) -> str:
    listed = ", ".join(ids[:_SHOWN])
    return f"{len(ids)}: {listed}{', ...' if len(ids) > _SHOWN else ''}"


# --------------------------------------------------------------------------------------------- the parsed files


@dataclass(frozen=True)
class _Shared:
    """One shared file's records by id: ``(record index, record)``."""

    source: str
    by_id: Mapping[str, tuple[int, Mapping[str, object]]]

    def get(self, person_id: str | None) -> tuple[int, Mapping[str, object]] | None:
        return None if person_id is None else self.by_id.get(person_id)


def _shared(records: Sequence[Mapping[str, object]] | None, source: str) -> _Shared:
    by_id: dict[str, tuple[int, Mapping[str, object]]] = {}
    for index, record in enumerate(records or ()):
        key = _fields.required(_id, record.get("wyId"), source, f"record {index}", "wyId")
        if key in by_id:
            raise WyscoutFileError(source, f"record {index}", "wyId", f"{key!r} is held twice (record {by_id[key][0]})")
        by_id[key] = (index, record)
    return _Shared(source, by_id)


@dataclass
class Prepared:
    """The parsed files of one competition, checked as a pair, with each match's event records grouped by match.

    ``matches`` holds ``(record index, game id, record)`` in file order. ``events`` holds each match's event records
    as ``(record index, record)`` in file order; :func:`map_match` takes a match's records out when it maps it.
    """

    matches: list[tuple[int, str, Mapping[str, object]]]
    events: dict[str, list[tuple[int, Mapping[str, object]]]]
    players: _Shared
    teams: _Shared
    competitions: _Shared
    coaches: _Shared
    referees: _Shared


def prepare(
    matches: Sequence[Mapping[str, object]],
    events: Sequence[Mapping[str, object]],
    players: Sequence[Mapping[str, object]],
    teams: Sequence[Mapping[str, object]],
    competitions: Sequence[Mapping[str, object]],
    coaches: Sequence[Mapping[str, object]] | None = None,
    referees: Sequence[Mapping[str, object]] | None = None,
) -> Prepared:
    """Index the parsed files and check the pair of the matches file and the events file.

    Raises:
        WyscoutFileError: for a match or shared record with no ``wyId`` or an id held twice, an event with no
            ``matchId``, an event of a match that the matches file does not hold, or a held match with no event (each
            names the ids, at most 10 of them).
    """
    placed: list[tuple[int, str, Mapping[str, object]]] = []
    seen: dict[str, int] = {}
    for index, record in enumerate(matches):
        game_id = _fields.required(_id, record.get("wyId"), MATCHES_SOURCE, f"record {index}", "wyId")
        if game_id in seen:
            raise WyscoutFileError(
                MATCHES_SOURCE, f"record {index}", "wyId", f"{game_id!r} is held twice (record {seen[game_id]})"
            )
        seen[game_id] = index
        placed.append((index, game_id, record))
    grouped: dict[str, list[tuple[int, Mapping[str, object]]]] = {}
    for index, record in enumerate(events):
        match_id = _fields.required(_id, record.get("matchId"), EVENTS_SOURCE, f"record {index}", "matchId")
        grouped.setdefault(match_id, []).append((index, record))
    not_held = sorted(set(grouped) - set(seen), key=int)
    if not_held:
        raise WyscoutFileError(
            EVENTS_SOURCE,
            "the file",
            "matchId",
            f"holds events of match ids that are no match of the matches file: {_shown(not_held)}",
        )
    no_event = sorted(set(seen) - set(grouped), key=int)
    if no_event:
        raise WyscoutFileError(
            MATCHES_SOURCE, "the file", "wyId", f"holds matches with no event in the events file: {_shown(no_event)}"
        )
    return Prepared(
        matches=placed,
        events=grouped,
        players=_shared(players, PLAYERS_SOURCE),
        teams=_shared(teams, TEAMS_SOURCE),
        competitions=_shared(competitions, COMPETITIONS_SOURCE),
        coaches=_shared(coaches, COACHES_SOURCE),
        referees=_shared(referees, REFEREES_SOURCE),
    )


def selected_places(prepared: Prepared, match_ids: Sequence[str] | None) -> list[int]:
    """The places in ``prepared.matches`` of the matches to read, in the order of the matches file.

    ``read_wyscout_matches`` refuses a bare text in place of a sequence of ids before any file is read.

    Raises:
        WyscoutFileError: for an id with no integer form, an id given twice, or an id of no match of the file.
    """
    if match_ids is None:
        return list(range(len(prepared.matches)))
    wanted: list[str] = []
    for given in match_ids:
        try:
            found = integer_id_text(given)
        except IdNotIntegerError:
            found = None
        if found is None:
            raise WyscoutFileError(MATCHES_SOURCE, "the match_ids given", "wyId", f"{given!r} has no integer form")
        wanted.append(found)
    twice = sorted({i for i, n in Counter(wanted).items() if n > 1}, key=int)
    if twice:
        raise WyscoutFileError(MATCHES_SOURCE, "the match_ids given", "wyId", f"ids given twice: {_shown(twice)}")
    places = {game_id: place for place, (_, game_id, _) in enumerate(prepared.matches)}
    unknown = sorted((i for i in wanted if i not in places), key=int)
    if unknown:
        raise WyscoutFileError(
            MATCHES_SOURCE, "the match_ids given", "wyId", f"ids of no match of the file: {_shown(unknown)}"
        )
    return sorted(places[i] for i in wanted)


# ------------------------------------------------------------------------------------------------- one match


def _value(record: Mapping[str, object], path: str) -> object:
    value: object = record
    for key in path.split("."):
        value = value.get(key) if isinstance(value, Mapping) else None
    return value


def _area(record: Mapping[str, object] | None, prefix: str, source: str, where: str, column: str) -> dict[str, object]:
    area = _value(record, prefix) if record is not None else None
    area = area if isinstance(area, Mapping) else {}
    return {
        f"{column}.id": _fields.read(_named_id, area.get("id"), source, where, f"{prefix}.id"),
        f"{column}.alpha2code": _fields.read(code, area.get("alpha2code"), source, where, f"{prefix}.alpha2code"),
        f"{column}.alpha3code": _fields.read(code, area.get("alpha3code"), source, where, f"{prefix}.alpha3code"),
        f"{column}.name": _fields.read(_decoded_text, area.get("name"), source, where, f"{prefix}.name"),
    }


class _LeftOutError(Exception):
    """A record that has no row: its ``left_out`` reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _event_value(read: Callable[[object], _T], value: object, record: str, field: str) -> _T:
    try:
        return read(value)
    except IdNotIntegerError:
        raise _LeftOutError("id_not_integer") from None
    except ValueError:
        raise WyscoutFileError(EVENTS_SOURCE, record, field, f"{value!r} does not read as its kind") from None


def _event_id(value: object, record: str, field: str) -> str | None:
    """An event id field in its integer form; a value with no integer form takes the record's row away."""
    if isinstance(value, bool) or value == "null":
        raise _LeftOutError("id_not_integer")
    found = _event_value(_id, value, record, field)
    return None if found is None else str(found)


@dataclass
class _Events:
    game_id: str
    home_team_id: str
    away_team_id: str
    left_out: LeftOutRows
    events: list[tuple[object, ...]]
    provider: list[tuple[object, ...]]
    tags: list[tuple[object, ...]]
    period_end_us: dict[int, int]

    def add(self, sequence: int, index: int, raw: Mapping[str, object], copies: Counter[str]) -> None:
        record = f"record {index}"
        try:
            event_id = _event_id(raw.get("id"), record, "id")
        except _LeftOutError as left:
            self.left_out.add(EVENTS_SOURCE, left.reason, index, _plain_record(raw))
            return
        if event_id is None:
            raise WyscoutFileError(EVENTS_SOURCE, record, "id", "has no value")
        try:
            longer = self._rows(sequence, record, event_id, raw, copies[event_id])
        except _LeftOutError as left:
            self.left_out.add(EVENTS_SOURCE, left.reason, index, _plain_record(raw))
            return
        copies[event_id] += 1
        if longer or undeclared(raw, DECLARED_EVENT):
            self.left_out.add(EVENTS_SOURCE, "undeclared_field", index, _plain_record(raw))

    def _rows(self, sequence: int, record: str, event_id: str, raw: Mapping[str, object], copy_index: int) -> bool:
        event_code = _event_id(raw.get("eventId"), record, "eventId")
        sub_raw = raw.get("subEventId")
        sub_code = None if sub_raw == "" else _event_id(sub_raw, record, "subEventId")
        type_code = None if event_code is None else event_code if sub_code is None else f"{event_code}/{sub_code}"
        if type_code not in EVENT_TYPES:
            raise _LeftOutError("type_outside_domain")
        period_code = _event_value(code, raw.get("matchPeriod"), record, "matchPeriod")
        if period_code is None:
            raise _LeftOutError("no_period")
        if period_code not in PERIOD_CODES:
            raise _LeftOutError("period_outside_domain")
        period = PERIOD_CODES[str(period_code)]
        timestamp = _event_value(seconds_us, raw.get("eventSec"), record, "eventSec")
        if timestamp is None:
            raise _LeftOutError("no_time")
        team_id = _event_id(raw.get("teamId"), record, "teamId")
        player_id = _event_id(raw.get("playerId"), record, "playerId")
        player_id = None if player_id == "0" else player_id
        if team_id is not None and team_id not in (self.home_team_id, self.away_team_id):
            raise WyscoutFileError(EVENTS_SOURCE, record, "teamId", f"{team_id!r} is not a team of the match")
        tag_ids: list[str] = []
        for i, item in enumerate(_fields.list(raw.get("tags"), EVENTS_SOURCE, record, "tags")):
            tag = _fields.object(item, EVENTS_SOURCE, record, f"tags[{i}]")
            tag_id = _event_id(tag.get("id"), record, f"tags[{i}].id")
            if tag_id is None:
                raise WyscoutFileError(EVENTS_SOURCE, record, f"tags[{i}].id", "has no value")
            if tag_id in tag_ids:
                raise WyscoutFileError(EVENTS_SOURCE, record, f"tags[{i}].id", f"{tag_id!r} is held twice")
            tag_ids.append(tag_id)
        given: list[tuple[float, float]] = []
        positions = _fields.list(raw.get("positions"), EVENTS_SOURCE, record, "positions")
        for i, item in enumerate(positions[:2]):
            point = _fields.object(item, EVENTS_SOURCE, record, f"positions[{i}]")
            px = _fields.required(_exact_real, point.get("x"), EVENTS_SOURCE, record, f"positions[{i}].x")
            py = _fields.required(_exact_real, point.get("y"), EVENTS_SOURCE, record, f"positions[{i}].y")
            given.append((px, py))
        reflect = team_id == self.away_team_id
        pair = (str(event_code), "" if sub_code is None else str(sub_code))
        start_listed = (*pair, "start") in PLACEHOLDER_SLOTS and len(given) > 0
        end_listed = (*pair, "end") in PLACEHOLDER_SLOTS and len(given) > 1
        x = y = end_x = end_y = None
        if team_id is not None and given:
            if not start_listed:
                x, y = _oriented(*given[0], reflect)
            if len(given) > 1 and not end_listed:
                end_x, end_y = _oriented(*given[1], reflect)
        start_given = given[0] if start_listed else (None, None)
        end_given = given[1] if end_listed else (None, None)
        key = (self.game_id, event_id, copy_index)
        self.events.append((*key, sequence, period, timestamp, team_id, player_id, type_code, x, y, end_x, end_y, None))
        self.provider.append(
            (
                *key,
                event_code,
                sub_code,
                _event_value(text, raw.get("eventName"), record, "eventName"),
                _event_value(text, raw.get("subEventName"), record, "subEventName"),
                period_code,
                *start_given,
                *end_given,
            )
        )
        self.tags.extend((*key, tag_id) for tag_id in tag_ids)
        if copy_index == 0:
            self.period_end_us[period] = max(self.period_end_us.get(period, 0), int(timestamp))
        return len(positions) > 2


def _table(rows: Sequence[tuple[object, ...]], declared: TableSchema) -> pa.Table:
    schema = declared.schema
    if not rows:
        return schema.empty_table()
    columns = list(zip(*rows, strict=True))
    return pa.Table.from_arrays([pa.array(c, type=f.type) for c, f in zip(columns, schema, strict=True)], schema=schema)


def _rows(rows: list[dict[str, object]], declared: TableSchema) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=declared.schema)


@dataclass(frozen=True)
class _Team:
    team_id: str
    side: str
    data: Mapping[str, object]
    where: str


def _teams_data(meta: Mapping[str, object], record: str) -> tuple[_Team, _Team]:
    data = _fields.object(meta.get("teamsData"), MATCHES_SOURCE, record, "teamsData")
    found: dict[str, _Team] = {}
    for key, value in data.items():
        where = f"teamsData.{key}"
        team = _fields.object(value, MATCHES_SOURCE, record, where)
        team_id = _fields.required(_id, team.get("teamId"), MATCHES_SOURCE, record, f"{where}.teamId")
        if _fields.read(_id, key, MATCHES_SOURCE, record, where) != team_id:
            raise WyscoutFileError(MATCHES_SOURCE, record, f"{where}.teamId", f"{team_id!r} is not its key {key!r}")
        side = _fields.required(code, team.get("side"), MATCHES_SOURCE, record, f"{where}.side")
        if side not in ("home", "away") or side in found:
            raise WyscoutFileError(MATCHES_SOURCE, record, f"{where}.side", f"{side!r} is not the other side")
        found[side] = _Team(team_id, side, team, where)
    if set(found) != {"home", "away"}:
        raise WyscoutFileError(MATCHES_SOURCE, record, "teamsData", "does not hold one home and one away team")
    if found["home"].team_id == found["away"].team_id:
        raise WyscoutFileError(MATCHES_SOURCE, record, "teamsData", "names one team twice")
    return found["home"], found["away"]


def _shared_record(
    shared: _Shared, key: str | None, left_out: LeftOutRows, declared: Mapping[str, object]
) -> Mapping[str, object] | None:
    """The shared record of an id, or ``None``; a record with new content gives one ``left_out`` row per match."""
    found = shared.get(key)
    if found is None:
        return None
    index, record = found
    if undeclared(record, declared):
        try:
            left_out.add(shared.source, "undeclared_field", index, record)
        except ValueError:
            pass  # the record is already set aside for this match (one person in two roles)
    return record


def map_match(prepared: Prepared, place: int) -> MatchTables:
    """Map one match of a prepared competition: the match record, its event records and the shared records it names
    in; each typed table, checked, and the report out. The match's event records leave ``prepared``.

    Raises:
        WyscoutFileError: for a damaged file (the module rules).
        IngestCheckError: for a table that fails one of the four checks.
    """
    index, game_id, meta = prepared.matches[place]
    record = f"record {index}"
    events = prepared.events.pop(game_id, [])
    left_out = LeftOutRows(game_id)
    match_new = undeclared(meta, DECLARED_MATCH)
    home, away = _teams_data(meta, record)
    match_new |= any(undeclared(team.data, DECLARED_TEAM_DATA) for team in (home, away))
    if match_new:
        left_out.add(MATCHES_SOURCE, "undeclared_field", index, meta)

    def read(reader: Callable[[object], _T], value: object, field: str) -> _T:
        return _fields.read(reader, value, MATCHES_SOURCE, record, field)

    team_records: dict[str, Mapping[str, object]] = {}
    for team in (home, away):
        found = _shared_record(prepared.teams, team.team_id, left_out, DECLARED_TEAM)
        if found is None:
            raise WyscoutFileError(MATCHES_SOURCE, record, f"{team.where}.teamId", "is no team of the teams file")
        team_records[team.team_id] = found
    names = {
        team.team_id: _fields.required(
            _decoded_text, team_records[team.team_id].get("name"), TEAMS_SOURCE, f"team {team.team_id}", "name"
        )
        for team in (home, away)
    }

    state = _Events(game_id, home.team_id, away.team_id, left_out, [], [], [], {})
    copies: Counter[str] = Counter()
    for sequence, (event_index, raw) in enumerate(events):
        state.add(sequence, event_index, raw, copies)

    duration = read(code, meta.get("duration"), "duration")
    if duration is not None:
        if duration not in DURATION_PERIODS:
            raise WyscoutFileError(MATCHES_SOURCE, record, "duration", f"{duration!r} is not a held duration")
        if set(state.period_end_us) != DURATION_PERIODS[str(duration)]:
            raise WyscoutFileError(
                MATCHES_SOURCE,
                record,
                "duration",
                f"{duration!r} is not the periods of the match's events: {sorted(state.period_end_us)}",
            )

    kickoff = read(_dateutc, meta.get("dateutc"), "dateutc")
    local = read(_local_date, meta.get("date"), "date")
    if local is not None and kickoff is not None and local[0] != kickoff:
        raise WyscoutFileError(MATCHES_SOURCE, record, "date", f"{meta.get('date')!r} is not the instant of dateutc")
    competition_id = _fields.required(_id, meta.get("competitionId"), MATCHES_SOURCE, record, "competitionId")
    competition = _shared_record(prepared.competitions, competition_id, left_out, DECLARED_COMPETITION)
    if competition is None:
        raise WyscoutFileError(MATCHES_SOURCE, record, "competitionId", "is no competition of the competitions file")
    comp_where = f"competition {competition_id}"

    def comp(reader: Callable[[object], object], path: str) -> object:
        return _fields.read(reader, competition.get(path), COMPETITIONS_SOURCE, comp_where, path)

    metadata = {
        "provider": PROVIDER,
        "game_id": game_id,
        "game_date": None if kickoff is None else kickoff.date(),
        "home_team": names[home.team_id],
        "home_team_id": home.team_id,
        "away_team": names[away.team_id],
        "away_team_id": away.team_id,
        "pitch_length": PITCH_LENGTH,
        "pitch_width": PITCH_WIDTH,
        "fps": None,
        "version": None,
        "coordinate_system": "cdf",
        "orientation": "static_home_away",
        "pitch_size_source": "assumed",
        "z_source": "absent",
        "speed_source": "absent",
        "schema_version": SCHEMA_VERSION,
        "source_file_id": None,
    }
    information = {
        "game_id": game_id,
        "competitionId": competition_id,
        "seasonId": read(_id, meta.get("seasonId"), "seasonId"),
        "roundId": read(_id, meta.get("roundId"), "roundId"),
        "gameweek": read(count, meta.get("gameweek"), "gameweek"),
        "groupName": read(_decoded_text, meta.get("groupName"), "groupName"),
        "label": read(_decoded_text, meta.get("label"), "label"),
        "venue": read(_decoded_text, meta.get("venue"), "venue"),
        "status": read(code, meta.get("status"), "status"),
        "winner": read(_named_id, meta.get("winner"), "winner"),
        DURATION_COLUMN: duration,
        "dateutc": None if kickoff is None else (kickoff - EPOCH) // timedelta(microseconds=1),
        "utc_offset": None if local is None else local[1],
        "competition.name": comp(_decoded_text, "name"),
        "competition.format": comp(_decoded_text, "format"),
        "competition.type": comp(code, "type"),
        **_area(competition, "area", COMPETITIONS_SOURCE, comp_where, "competition.area"),
    }

    teams: list[dict[str, object]] = []
    teams_wyscout: list[dict[str, object]] = []
    persons: list[dict[str, object]] = []
    persons_wyscout: list[dict[str, object]] = []
    players: list[dict[str, object]] = []
    players_wyscout: list[dict[str, object]] = []
    substitutions: list[dict[str, object]] = []

    held_people: set[tuple[str, str]] = set()

    def add_person(
        kind: str,
        person_id: str,
        team_id: str | None,
        role: str | None,
        shared: _Shared,
        place: int,
        item: Mapping[str, object],
    ) -> None:
        if (kind, person_id) in held_people:  # the first item in file order keeps the row (key_held_twice)
            left_out.add(PERSON_SOURCE, "key_held_twice", place, item)
            return
        held_people.add((kind, person_id))
        person = _shared_record(shared, person_id, left_out, DECLARED_PERSON)
        where = f"person {person_id}"

        def person_text(path: str) -> object:
            return None if person is None else _fields.read(_given_text, person.get(path), shared.source, where, path)

        persons.append(
            {
                "game_id": game_id,
                "person_id": person_id,
                "person_kind": kind,
                "team_id": team_id,
                "role": role,
                "first_name": person_text("firstName"),
                "last_name": person_text("lastName"),
                "short_name": person_text("shortName"),
            }
        )
        persons_wyscout.append(
            {
                "game_id": game_id,
                "person_kind": kind,
                "person_id": person_id,
                "middleName": person_text("middleName"),
                "birthDate": None
                if person is None
                else _fields.read(day, person.get("birthDate"), shared.source, where, "birthDate"),
                **_area(person, "birthArea", shared.source, where, "birthArea"),
                **_area(person, "passportArea", shared.source, where, "passportArea"),
                "currentTeamId": None
                if person is None
                else _fields.read(_named_id, person.get("currentTeamId"), shared.source, where, "currentTeamId"),
            }
        )

    for team_place, team in enumerate((home, away)):
        data, where, shared_team = team.data, team.where, team_records[team.team_id]
        team_where = f"team {team.team_id}"
        teams.append({"game_id": game_id, "team_id": team.team_id, "name": names[team.team_id], "ground": team.side})
        coach_id = read(_named_id, data.get("coachId"), f"{where}.coachId")
        teams_wyscout.append(
            {
                "game_id": game_id,
                "team_id": team.team_id,
                **{
                    name: read(count, data.get(name), f"{where}.{name}")
                    for name in ("score", "scoreHT", "scoreET", "scoreP")
                },
                "hasFormation": read(flag, data.get("hasFormation"), f"{where}.hasFormation"),
                "coachId": coach_id,
                "officialName": _fields.read(
                    _decoded_text, shared_team.get("officialName"), TEAMS_SOURCE, team_where, "officialName"
                ),
                "city": _fields.read(_decoded_text, shared_team.get("city"), TEAMS_SOURCE, team_where, "city"),
                "type": _fields.read(code, shared_team.get("type"), TEAMS_SOURCE, team_where, "type"),
                **_area(shared_team, "area", TEAMS_SOURCE, team_where, "area"),
            }
        )
        if coach_id is not None:
            coach_item = {f"teamsData.{team.team_id}.coachId": data.get("coachId")}
            add_person("coach", str(coach_id), team.team_id, None, prepared.coaches, team_place, coach_item)
        formation = _fields.object(data.get("formation"), MATCHES_SOURCE, record, f"{where}.formation")
        for list_name, is_starter in (("lineup", True), ("bench", False)):
            for i, raw_item in enumerate(
                _fields.list(formation.get(list_name), MATCHES_SOURCE, record, f"{where}.formation.{list_name}")
            ):
                item_where = f"{where}.formation.{list_name}[{i}]"
                item = _fields.object(raw_item, MATCHES_SOURCE, record, item_where)
                player_id = _fields.required(
                    _named_id, item.get("playerId"), MATCHES_SOURCE, record, f"{item_where}.playerId"
                )
                person = _shared_record(prepared.players, player_id, left_out, DECLARED_PLAYER)
                player_where = f"player {player_id}"

                def player_value(
                    reader: Callable[[object], object],
                    path: str,
                    person: Mapping[str, object] | None = person,
                    player_where: str = player_where,
                ) -> object:
                    if person is None:
                        return None
                    return _fields.read(reader, _value(person, path), PLAYERS_SOURCE, player_where, path)

                role = player_value(code, "role.code2")
                if person is not None:  # no record: nothing in the files decides its keeper flag, so no row
                    players.append(
                        {
                            "game_id": game_id,
                            "team_id": team.team_id,
                            "player_id": player_id,
                            "name": player_value(_given_text, "shortName"),
                            "nickname": None,
                            "first_name": player_value(_given_text, "firstName"),
                            "last_name": player_value(_given_text, "lastName"),
                            "jersey_number": None,
                            "position": role,
                            "is_starter": is_starter,
                            "minutes_played": None,
                            "minutes_ball_in_play": None,
                            "minutes_in_possession": None,
                            "minutes_out_possession": None,
                            "is_goalkeeper": role == "GK",  # the player's main role, not a role of the match
                            "is_goalkeeper_source": "native",
                        }
                    )
                players_wyscout.append(
                    {
                        "game_id": game_id,
                        "team_id": team.team_id,
                        "player_id": player_id,
                        "formation_list": list_name,
                        "goals": read(_stat, item.get("goals"), f"{item_where}.goals"),
                        "ownGoals": read(code, item.get("ownGoals"), f"{item_where}.ownGoals"),
                        "assists": read(_stat, item.get("assists"), f"{item_where}.assists"),
                        "yellowCards": read(_minute, item.get("yellowCards"), f"{item_where}.yellowCards"),
                        "redCards": read(_minute, item.get("redCards"), f"{item_where}.redCards"),
                        "middleName": player_value(_given_text, "middleName"),
                        "birthDate": player_value(day, "birthDate"),
                        "height": player_value(_size, "height"),
                        "weight": player_value(_size, "weight"),
                        "foot": player_value(_given_text, "foot"),
                        **_area(person, "birthArea", PLAYERS_SOURCE, player_where, "birthArea"),
                        **_area(person, "passportArea", PLAYERS_SOURCE, player_where, "passportArea"),
                        "currentTeamId": player_value(_named_id, "currentTeamId"),
                        "currentNationalTeamId": player_value(_named_id, "currentNationalTeamId"),
                        "role.code2": role,
                        "role.code3": player_value(code, "role.code3"),
                        "role.name": player_value(_decoded_text, "role.name"),
                    }
                )
        raw_subs = formation.get("substitutions")
        subs = () if raw_subs == "null" else _fields.list(raw_subs, MATCHES_SOURCE, record, f"{where}.substitutions")
        for i, raw_sub in enumerate(subs):
            sub_where = f"{where}.formation.substitutions[{i}]"
            sub = _fields.object(raw_sub, MATCHES_SOURCE, record, sub_where)
            substitutions.append(
                {
                    "game_id": game_id,
                    "team_id": team.team_id,
                    "index": i,
                    "playerIn": read(_named_id, sub.get("playerIn"), f"{sub_where}.playerIn"),
                    "playerOut": read(_named_id, sub.get("playerOut"), f"{sub_where}.playerOut"),
                    "minute": read(count, sub.get("minute"), f"{sub_where}.minute"),
                    "assists": read(_stat, sub.get("assists"), f"{sub_where}.assists"),
                }
            )
    for i, raw_referee in enumerate(_fields.list(meta.get("referees"), MATCHES_SOURCE, record, "referees")):
        referee = _fields.object(raw_referee, MATCHES_SOURCE, record, f"referees[{i}]")
        referee_id = read(_named_id, referee.get("refereeId"), f"referees[{i}].refereeId")
        if referee_id is None:
            raise WyscoutFileError(MATCHES_SOURCE, record, f"referees[{i}].refereeId", "has no value")
        role = read(code, referee.get("role"), f"referees[{i}].role")
        referee_role = None if role is None else str(role)
        referee_item = {f"referees[{i}]": raw_referee}
        add_person("referee", str(referee_id), None, referee_role, prepared.referees, 2 + i, referee_item)

    periods = [
        {
            "game_id": game_id,
            "period_id": period,
            "start_frame_id": None,
            "end_frame_id": None,
            "start_timestamp": 0,
            "end_timestamp": end_us,
            "duration": end_us,
            "home_attacks_right": None,  # each row is in its team's frame: a period has no direction
            "direction_source": None,
            "team_lists_swapped": False,  # a list swap cannot occur: the provider gives each player by its own id
            "zero_source": "period_clock",
        }
        for period, end_us in sorted(state.period_end_us.items())
    ]

    tables: dict[str, pa.Table] = {
        "metadata": _rows([metadata], METADATA),
        "teams": _rows(teams, TEAMS),
        "players": _rows(players, PLAYERS),
        "persons": _rows(persons, PERSONS),
        "periods": _rows(periods, PERIODS),
        "events": _table(state.events, EVENTS),
        "tracking": TRACKING.schema.empty_table(),
        "tracking_repeats": TRACKING_REPEATS.schema.empty_table(),
        "tracking_unidentified": TRACKING_UNIDENTIFIED.schema.empty_table(),  # each player by its own id
        "tracking_absent": TRACKING_ABSENT.schema.empty_table(),  # no tracking: no frame of the off-pitch mark
        "officials_tracking": OFFICIALS_TRACKING.schema.empty_table(),
        "events_wyscout": _table(state.provider, EVENTS_WYSCOUT),
        "events_wyscout_tags": _table(state.tags, EVENTS_WYSCOUT_TAGS),
        "match_information_wyscout": _rows([information], MATCH_INFORMATION_WYSCOUT),
        "teams_wyscout": _rows(teams_wyscout, TEAMS_WYSCOUT),
        "players_wyscout": _rows(players_wyscout, PLAYERS_WYSCOUT),
        "persons_wyscout": _rows(persons_wyscout, PERSONS_WYSCOUT),
        "substitutions_wyscout": _rows(substitutions, SUBSTITUTIONS_WYSCOUT),
        "left_out": left_out.table(),
    }
    declared = (
        METADATA,
        TEAMS,
        PLAYERS,
        PERSONS,
        PERIODS,
        EVENTS,
        TRACKING,
        TRACKING_REPEATS,
        TRACKING_UNIDENTIFIED,
        TRACKING_ABSENT,
        OFFICIALS_TRACKING,
        EVENTS_WYSCOUT,
        EVENTS_WYSCOUT_TAGS,
        MATCH_INFORMATION_WYSCOUT,
        TEAMS_WYSCOUT,
        PLAYERS_WYSCOUT,
        PERSONS_WYSCOUT,
        SUBSTITUTIONS_WYSCOUT,
        LEFT_OUT,
    )
    check_tables(tables, {t.name: t for t in declared}, PROVIDER, {"events": {"type": EVENT_TYPES}})
    report = IngestReport(
        records_read=len(events) + 1,
        rows_written={name: table.num_rows for name, table in tables.items()},
        left_out=left_out.counts(),
    )
    return MatchTables(tables=tables, report=report)
