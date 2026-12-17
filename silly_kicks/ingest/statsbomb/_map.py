"""The StatsBomb map: one match's parsed match object, event records, and optional lineups and 360 records in; typed
tables out (ADR-142).

The map is pure: it reads no file (:mod:`silly_kicks.ingest.statsbomb._read` does) and returns each table after the
four checks of :func:`~silly_kicks.ingest.checks.check_tables`.

- Each held field has one home: a column of a common table (``metadata``, ``teams``, ``players``, ``persons``,
  ``periods``, ``events``) or of a StatsBomb provider table. The match object gives the match id, the two teams and
  the home team (held: in 4,288 of 4,288 matches the team of the first ``Starting XI`` event is that home team), the
  managers and the referee (``persons``) and ``match_information_statsbomb``. StatsBomb has no tracking: ``tracking``,
  ``tracking_repeats``, ``tracking_absent`` and ``officials_tracking`` have no rows.
- ``events``: one row per event record, in file order (``sequence`` is the record's place in the file). ``type`` is
  ``type.name``; ``timestamp`` is the period clock ``HH:MM:SS.fff`` (``zero_source`` ``period_clock``). The end
  location is the record's ``pass``, ``carry``, ``shot`` or ``goalkeeper`` ``end_location``; a record that holds two
  is a damaged file. ``events_statsbomb`` holds each other path; the two lists of objects in an event have their own
  tables (``shot_freeze_frame_players_statsbomb``, ``tactics_lineup_players_statsbomb``).
- Coordinates (ADR-142 point 6): StatsBomb's 120 x 80 grid is scaled to the assumed 105 x 68 pitch, centred, y negated:
  (x, y) → (x * 105/120 - 52.5, 34 - y * 68/80). The source position is held: no cell-centre shift, no offset, no clip
  (those are steps of the SPADL converter, which reads the fidelity versions from ``match_information_statsbomb``). A
  third location value (the height) is held as given in ``location.z`` or ``shot.end_location.z``.
- Orientation ``static_home_away`` (ADR-142 point 6): in a StatsBomb event the acting team attacks to positive x, so
  each position of an away team's event is reflected, (x, y) → (-x, -y): its location, end location, shot freeze frame
  and 360 frame. An event with no team has no direction: its positions are null. ``periods.home_attacks_right`` is null:
  events give no direction of play per period.
- The lineups file (the pining form; the open form has none): ``players`` and the lineups provider tables. Without it
  ``players``, ``players_statsbomb``, ``player_positions_statsbomb``, ``player_cards_statsbomb``,
  ``team_formations_statsbomb`` and ``team_lineup_events_statsbomb`` have no rows. ``is_starter`` is true for a player
  of its team's ``Starting XI`` event lineup (stated), false for each other lineups player.
- The 360 file: ``freeze_frames_statsbomb`` (one row per player) and ``visible_areas_statsbomb`` (one row per vertex);
  each frame names its event by ``event_uuid``.
- New content (a field that the declared structure does not know): the record keeps its rows, and a ``left_out`` row
  (reason ``undeclared_field``) holds the whole record. An event record whose ``type.name`` is not one of
  :data:`EVENT_TYPES`, or that has none (``type_outside_domain``), with no ``period`` (``no_period``), no
  ``timestamp`` (``no_time``), a ``period`` outside the domain (``period_outside_domain``) or an id with no integer
  form (``id_not_integer``, also ``tactics.formation``) has no row; ``left_out`` holds it. A manager or referee
  object with a null id and another field given has no ``persons`` row: ``left_out`` holds it (reason ``no_key``,
  source ``statsbomb_match_person``, as ``{field: object}``; held: 72 manager and 36 referee objects in 36 pining
  matches). A manager or referee object whose each field is null is an absent person: no row (held: 2 pining
  referee objects).
- A damaged file stops the match with :class:`StatsbombFileError`: a value that does not read as its kind, a record
  with no key value, a value that the format cannot hold (two end locations; a visible area with an odd count of
  values), a team that is not a team of the match, a home team that is no team of the events, or a 360 frame of no
  event.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

import pyarrow as pa

from silly_kicks.ingest._json_fields import FieldReader, undeclared
from silly_kicks.ingest._json_values import (
    clock_us,
    code,
    count,
    date_time_precision,
    date_time_us,
    day,
    flag,
    number,
    real,
    text,
)
from silly_kicks.ingest._provider_paths import flatten
from silly_kicks.ingest.checks import check_tables
from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text
from silly_kicks.ingest.report import IngestReport, LeftOutRows, MatchTables
from silly_kicks.ingest.schema import (
    EVENTS,
    LEFT_OUT,
    METADATA,
    OFFICIALS_TRACKING,
    PERIOD_IDS,
    PERIODS,
    PERSONS,
    PLAYERS,
    SCHEMA_VERSION,
    TEAMS,
    TRACKING,
    TRACKING_ABSENT,
    TRACKING_REPEATS,
    TRACKING_UNIDENTIFIED,
    IdForm,
    Kind,
    TableSchema,
)
from silly_kicks.ingest.statsbomb._errors import StatsbombFileError
from silly_kicks.ingest.statsbomb._event_paths import EVENT_PATHS, SHOT_FREEZE_FRAME_PATHS, TACTICS_LINEUP_PATHS
from silly_kicks.ingest.statsbomb._read import EVENTS_SOURCE, LINEUPS_SOURCE, MATCH_SOURCE, THREE_SIXTY_SOURCE
from silly_kicks.ingest.statsbomb._tables import (
    END_LOCATION_PATHS,
    EVENT_TYPES,
    EVENTS_STATSBOMB,
    FREEZE_FRAMES_STATSBOMB,
    MATCH_INFORMATION_STATSBOMB,
    PERSONS_STATSBOMB,
    PLAYER_CARDS_STATSBOMB,
    PLAYER_POSITIONS_STATSBOMB,
    PLAYERS_STATSBOMB,
    PROVIDER_EVENT_PATHS,
    SHOT_FREEZE_FRAME_PLAYERS_STATSBOMB,
    TACTICS_LINEUP_PLAYERS_STATSBOMB,
    TEAM_FORMATIONS_STATSBOMB,
    TEAM_LINEUP_EVENTS_STATSBOMB,
    TEAMS_STATSBOMB,
    THREE_SIXTY_FRAMES_STATSBOMB,
    VISIBLE_AREAS_STATSBOMB,
    Z_PATHS,
)
from silly_kicks.providers.statsbomb.parse import picture_teams

__all__ = ["DECLARED_LINEUP_TEAM", "DECLARED_MATCH", "DECLARED_THREE_SIXTY", "PROVIDER", "map_match", "to_cdf"]

PROVIDER = "statsbomb"

PERSON_SOURCE = "statsbomb_match_person"
"""The ``left_out`` source of a manager or referee object of the match object."""

_T = TypeVar("_T")

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
SB_LENGTH = 120.0
SB_WIDTH = 80.0

_FIELDS = FieldReader(StatsbombFileError)
_read = _FIELDS.read
_required = _FIELDS.required
_object = _FIELDS.object
_list = _FIELDS.list

_SHOT_FREEZE_FRAME = "shot.freeze_frame"
_TACTICS_LINEUP = "tactics.lineup"
_CHILD_LISTS = (_SHOT_FREEZE_FRAME, _TACTICS_LINEUP)
_FORMATION_PATHS = frozenset({"tactics.formation"})
_EVENT_NAMES = frozenset(name for name, *_ in EVENT_PATHS)
_CHILD_NAMES = {
    _SHOT_FREEZE_FRAME: frozenset(name for name, *_ in SHOT_FREEZE_FRAME_PATHS),
    _TACTICS_LINEUP: frozenset(name for name, *_ in TACTICS_LINEUP_PATHS),
}

_COUNTRY: dict[str, object] = {"id": None, "name": None}
_MANAGER: dict[str, object] = {"id": None, "name": None, "nickname": None, "dob": None, "country": _COUNTRY}


def _side(side: str) -> dict[str, object]:
    return {
        f"{side}_team_id": None,
        f"{side}_team_name": None,
        f"{side}_team_gender": None,
        f"{side}_team_group": None,
        "country": _COUNTRY,
        "managers": [_MANAGER],
    }


DECLARED_MATCH: Mapping[str, object] = {
    "match_id": None,
    "match_date": None,
    "kick_off": None,
    "competition": {"competition_id": None, "country_name": None, "competition_name": None},
    "season": {"season_id": None, "season_name": None},
    "home_team": _side("home"),
    "away_team": _side("away"),
    "home_score": None,
    "away_score": None,
    "attendance": None,
    "behind_closed_doors": None,
    "neutral_ground": None,
    "collection_status": None,
    "play_status": None,
    "match_status": None,
    "match_status_360": None,
    "last_updated": None,
    "last_updated_360": None,
    "metadata": {"data_version": None, "shot_fidelity_version": None, "xy_fidelity_version": None},
    "match_week": None,
    "competition_stage": {"id": None, "name": None},
    "stadium": {"id": None, "name": None, "country": _COUNTRY},
    "referee": {"id": None, "name": None, "country": _COUNTRY},
}
"""The declared structure of a StatsBomb match object (the held leaf paths of the 327 pining match files)."""

DECLARED_LINEUP_TEAM: Mapping[str, object] = {
    "team_id": None,
    "team_name": None,
    "lineup": [
        {
            "player_id": None,
            "player_name": None,
            "player_nickname": None,
            "birth_date": None,
            "player_gender": None,
            "player_height": None,
            "player_weight": None,
            "jersey_number": None,
            "country": _COUNTRY,
            "cards": [{"time": None, "card_type": None, "reason": None, "period": None}],
            "positions": [
                {
                    "position_id": None,
                    "position": None,
                    "from": None,
                    "to": None,
                    "from_period": None,
                    "to_period": None,
                    "start_reason": None,
                    "end_reason": None,
                    "counterpart_id": None,
                    "counterpart_name": None,
                }
            ],
            "stats": {
                "own_goals": None,
                "goals": None,
                "assists": None,
                "penalties_scored": None,
                "penalties_missed": None,
                "penalties_saved": None,
            },
        }
    ],
    "formations": [{"period": None, "timestamp": None, "reason": None, "formation": None}],
    "events": [
        {"period": None, "timestamp": None, "type": None, "outcome": None, "player_id": None, "player_name": None}
    ],
}
"""The declared structure of one team record of a StatsBomb lineups file (the held leaf paths of the 327)."""

DECLARED_THREE_SIXTY: Mapping[str, object] = {
    "event_uuid": None,
    "match_id": None,
    "visible_area": None,
    "freeze_frame": [{"teammate": None, "actor": None, "keeper": None, "location": None}],
}
"""The declared structure of one StatsBomb 360 frame record."""


# ------------------------------------------------------------------------------------------------- value readers


def seconds_us(value: object) -> int | None:
    """A span given in seconds as whole µs (``rint``, off by at most 0.5 µs).

    Examples:
        >>> seconds_us(1.243481), seconds_us(None)
        (1243481, None)
    """
    value = number(value)
    return None if value is None else round(value * 1_000_000)


def _text_id(value: object) -> str | None:
    result = text(value)
    if value is not None and result is None:
        raise ValueError(f"{value!r} is not an id text")
    return result


def to_cdf(x: float, y: float) -> tuple[float, float]:
    """A StatsBomb position (120 x 80, origin top left, y down) in CDF metres on the assumed 105 x 68 pitch.

    Examples:
        >>> to_cdf(60.0, 40.0), to_cdf(120.0, 0.0)
        ((0.0, 0.0), (52.5, 34.0))
    """
    return x * (PITCH_LENGTH / SB_LENGTH) - PITCH_LENGTH / 2, PITCH_WIDTH / 2 - y * (PITCH_WIDTH / SB_WIDTH)


def _oriented(x: float, y: float, reflect: bool) -> tuple[float, float]:
    cx, cy = to_cdf(x, y)
    return (0.0 - cx, 0.0 - cy) if reflect else (cx, cy)  # 0.0 - 0.0 is 0.0, never -0.0


def _reader(kind: Kind, form: IdForm | None, name: str) -> Callable[[object], object]:
    if name in _FORMATION_PATHS:
        return integer_id_text  # a formation given as a JSON integer: its integer text form
    if kind is Kind.ID:
        return integer_id_text if form is IdForm.INTEGER else _text_id
    readers: dict[Kind, Callable[[object], object]] = {
        Kind.CODE: code,
        Kind.TEXT: text,
        Kind.FLAG: flag,
        Kind.REAL: real,
        Kind.COUNT: count,
        Kind.TIME: seconds_us,
    }
    return readers[kind]


def _list_reader(read: Callable[[object], object]) -> Callable[[object], object]:
    def read_list(value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError(f"{value!r} is not a list")
        return [read(item) for item in value]

    return read_list


def _column_readers(
    paths: Iterable[tuple[str, Kind, IdForm | None, bool]],
) -> tuple[tuple[str, Callable[[object], object]], ...]:
    result = []
    for name, kind, form, is_list in paths:
        read = _reader(kind, form, name)
        result.append((name, _list_reader(read) if is_list else read))
    return tuple(result)


_EVENT_READERS = _column_readers(PROVIDER_EVENT_PATHS)
_FREEZE_FRAME_READERS = _column_readers(entry for entry in SHOT_FREEZE_FRAME_PATHS if entry[0] != "location")
_LINEUP_READERS = _column_readers(TACTICS_LINEUP_PATHS)
_LINEUP_PLAYER_ID = 4 + [name for name, _ in _LINEUP_READERS].index("player.id")
"""The place of ``player.id`` in a ``tactics_lineup_players_statsbomb`` row (after the key and ``index``)."""


def _sub(value: object) -> Mapping[str, object]:
    """A nested object, or an empty one where the field is null (a null country: held in 36 match objects)."""
    return value if isinstance(value, Mapping) else {}


def _all_null(value: object) -> bool:
    """An object whose each field is null (at any depth): it holds no value, as an absent object."""
    if isinstance(value, Mapping):
        return all(_all_null(item) for item in value.values())
    return value is None


def _flatten(value: object, prefix: str, leaves: dict[str, object], lists: dict[str, object]) -> None:
    flatten(value, prefix, leaves, lists, _CHILD_LISTS)


def _location(value: object, record: str, field: str) -> list[float] | None:
    """A location list of 2 or more numbers; another value is a damaged file. The caller compares its length with the
    values that its path declares."""
    if value is None:
        return None
    if not isinstance(value, list) or len(value) < 2:
        raise StatsbombFileError(EVENTS_SOURCE, record, field, f"{value!r} is not a location of 2 or more numbers")
    return [_required(real, item, EVENTS_SOURCE, record, field) for item in value]


# --------------------------------------------------------------------------------------------- the match object


@dataclass(frozen=True)
class _Match:
    game_id: str
    home_team_id: str
    away_team_id: str
    home_team: str
    away_team: str


def _match(meta: Mapping[str, object]) -> _Match:
    home = _object(meta.get("home_team"), MATCH_SOURCE, "match", "home_team")
    away = _object(meta.get("away_team"), MATCH_SOURCE, "match", "away_team")
    match = _Match(
        game_id=_required(integer_id_text, meta.get("match_id"), MATCH_SOURCE, "match", "match_id"),
        home_team_id=_required(integer_id_text, home.get("home_team_id"), MATCH_SOURCE, "match", "home_team_id"),
        away_team_id=_required(integer_id_text, away.get("away_team_id"), MATCH_SOURCE, "match", "away_team_id"),
        home_team=_required(text, home.get("home_team_name"), MATCH_SOURCE, "match", "home_team_name"),
        away_team=_required(text, away.get("away_team_name"), MATCH_SOURCE, "match", "away_team_name"),
    )
    if match.home_team_id == match.away_team_id:
        raise StatsbombFileError(MATCH_SOURCE, "match", "away_team_id", "is the home team")
    return match


def _match_value(read: Callable[[object], object], meta: Mapping[str, object], path: str) -> object:
    value: object = meta
    for key in path.split("."):
        value = value.get(key) if isinstance(value, Mapping) else None
    return _read(read, value, MATCH_SOURCE, "match", path)


def _metadata_table(meta: Mapping[str, object], match: _Match) -> pa.Table:
    row = {
        "provider": PROVIDER,
        "game_id": match.game_id,
        "game_date": _match_value(day, meta, "match_date"),
        "home_team": match.home_team,
        "home_team_id": match.home_team_id,
        "away_team": match.away_team,
        "away_team_id": match.away_team_id,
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
    return pa.Table.from_pylist([row], schema=METADATA.schema)


def _teams_tables(meta: Mapping[str, object], match: _Match) -> tuple[pa.Table, pa.Table]:
    common, provider = [], []
    for side, team_id, name in (
        ("home", match.home_team_id, match.home_team),
        ("away", match.away_team_id, match.away_team),
    ):
        common.append({"game_id": match.game_id, "team_id": team_id, "name": name, "ground": side})
        provider.append(
            {
                "game_id": match.game_id,
                "team_id": team_id,
                "gender": _match_value(code, meta, f"{side}_team.{side}_team_gender"),
                "group": _match_value(text, meta, f"{side}_team.{side}_team_group"),
                "country_id": _match_value(integer_id_text, meta, f"{side}_team.country.id"),
                "country_name": _match_value(text, meta, f"{side}_team.country.name"),
            }
        )
    return pa.Table.from_pylist(common, schema=TEAMS.schema), pa.Table.from_pylist(
        provider, schema=TEAMS_STATSBOMB.schema
    )


def _persons_tables(meta: Mapping[str, object], match: _Match, left_out: LeftOutRows) -> tuple[pa.Table, pa.Table]:
    common: list[dict[str, object]] = []
    provider: list[dict[str, object]] = []
    place = 0  # the person's place in the order home managers, away managers, referee

    def add(person: Mapping[str, object], kind: str, team_id: str | None, field: str) -> None:
        nonlocal place
        place += 1
        if _all_null(person):  # an absent person (held: 2 pining referee objects; 0 manager objects)
            return
        person_id = _read(integer_id_text, person.get("id"), MATCH_SOURCE, "match", f"{field}.id")
        if person_id is None:  # held: 72 manager and 36 referee objects in 36 pining matches, each with a name
            left_out.add(PERSON_SOURCE, "no_key", place - 1, {field: dict(person)})
            return
        common.append(
            {
                "game_id": match.game_id,
                "person_id": person_id,
                "person_kind": kind,
                "team_id": team_id,
                "role": None,
                "first_name": None,
                "last_name": None,
                "short_name": None,
            }
        )
        country = _sub(person.get("country"))
        provider.append(
            {
                "game_id": match.game_id,
                "person_kind": kind,
                "person_id": person_id,
                "name": _read(text, person.get("name"), MATCH_SOURCE, "match", f"{field}.name"),
                "nickname": _read(text, person.get("nickname"), MATCH_SOURCE, "match", f"{field}.nickname"),
                "birth_date": _read(day, person.get("dob"), MATCH_SOURCE, "match", f"{field}.dob"),
                "country_id": _read(integer_id_text, country.get("id"), MATCH_SOURCE, "match", f"{field}.country.id"),
                "country_name": _read(text, country.get("name"), MATCH_SOURCE, "match", f"{field}.country.name"),
            }
        )

    for side, team_id in (("home", match.home_team_id), ("away", match.away_team_id)):
        team = _object(meta.get(f"{side}_team"), MATCH_SOURCE, "match", f"{side}_team")
        for i, manager in enumerate(_list(team.get("managers"), MATCH_SOURCE, "match", f"{side}_team.managers")):
            where = f"{side}_team.managers[{i}]"
            add(_object(manager, MATCH_SOURCE, "match", where), "coach", team_id, where)
    referee = meta.get("referee")
    if referee is not None:
        add(_object(referee, MATCH_SOURCE, "match", "referee"), "referee", None, "referee")
    return pa.Table.from_pylist(common, schema=PERSONS.schema), pa.Table.from_pylist(
        provider, schema=PERSONS_STATSBOMB.schema
    )


def _match_information_table(meta: Mapping[str, object], match: _Match) -> pa.Table:
    fields: dict[str, tuple[Callable[[object], object], str]] = {
        "competition_id": (integer_id_text, "competition.competition_id"),
        "competition_name": (text, "competition.competition_name"),
        "competition_country_name": (text, "competition.country_name"),
        "competition_stage_id": (integer_id_text, "competition_stage.id"),
        "competition_stage_name": (text, "competition_stage.name"),
        "season_id": (integer_id_text, "season.season_id"),
        "season_name": (text, "season.season_name"),
        "stadium_id": (integer_id_text, "stadium.id"),
        "stadium_name": (text, "stadium.name"),
        "stadium_country_id": (integer_id_text, "stadium.country.id"),
        "stadium_country_name": (text, "stadium.country.name"),
        "home_score": (count, "home_score"),
        "away_score": (count, "away_score"),
        "attendance": (count, "attendance"),
        "behind_closed_doors": (flag, "behind_closed_doors"),
        "neutral_ground": (flag, "neutral_ground"),
        "kick_off": (clock_us, "kick_off"),
        "match_week": (count, "match_week"),
        "match_status": (code, "match_status"),
        "match_status_360": (code, "match_status_360"),
        "collection_status": (code, "collection_status"),
        "play_status": (code, "play_status"),
        "last_updated": (date_time_us, "last_updated"),
        "last_updated_precision": (date_time_precision, "last_updated"),
        "last_updated_360": (date_time_us, "last_updated_360"),
        "last_updated_360_precision": (date_time_precision, "last_updated_360"),
        "data_version": (text, "metadata.data_version"),
        "xy_fidelity_version": (count, "metadata.xy_fidelity_version"),
        "shot_fidelity_version": (count, "metadata.shot_fidelity_version"),
    }
    row: dict[str, object] = {"game_id": match.game_id}
    row.update({name: _match_value(read, meta, path) for name, (read, path) in fields.items()})
    return pa.Table.from_pylist([row], schema=MATCH_INFORMATION_STATSBOMB.schema)


# ------------------------------------------------------------------------------------------------------- events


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
        raise StatsbombFileError(EVENTS_SOURCE, record, field, f"{value!r} does not read as its kind") from None


def _child_rows(
    items: object,
    readers: tuple[tuple[str, Callable[[object], object]], ...],
    names: frozenset[str],
    key: tuple[str, str, int],
    record: str,
    field: str,
    position: Callable[[object, str], tuple[float | None, float | None]] | None,
) -> tuple[list[tuple[object, ...]], bool]:
    rows: list[tuple[object, ...]] = []
    new_content = False
    for index, item in enumerate(_list(items, EVENTS_SOURCE, record, field)):
        where = f"{field}[{index}]"
        leaves: dict[str, object] = {}
        _flatten(_object(item, EVENTS_SOURCE, record, where), "", leaves, {})
        new_content |= any(name not in names for name in leaves)
        values = [_event_value(read, leaves.get(name), record, f"{where}.{name}") for name, read in readers]
        xy = position(leaves.get("location"), f"{where}.location") if position is not None else ()
        rows.append((*key, index, *xy, *values))
    return rows, new_content


@dataclass
class _Events:
    match: _Match
    left_out: LeftOutRows
    events: list[tuple[object, ...]]
    provider: list[tuple[object, ...]]
    freeze_frame_players: list[tuple[object, ...]]
    lineup_players: list[tuple[object, ...]]
    first_copy: dict[str, tuple[int, str | None]]
    starters: dict[str, set[str]]
    period_end_us: dict[int, int]
    teams_seen: set[str]

    def add(self, index: int, raw: Mapping[str, object], copies: Counter[str]) -> None:
        record = f"record {index}"
        leaves: dict[str, object] = {}
        lists: dict[str, object] = {}
        _flatten(raw, "", leaves, lists)
        event_id = _required(_text_id, leaves.get("id"), EVENTS_SOURCE, record, "id")
        new_content = any(name not in _EVENT_NAMES for name in leaves)
        try:
            new_in_lists = self._rows(index, record, event_id, leaves, lists, copies[event_id])
        except _LeftOutError as left:
            self.left_out.add(EVENTS_SOURCE, left.reason, index, raw)
            return
        copies[event_id] += 1
        new_content |= new_in_lists
        if new_content:
            self.left_out.add(EVENTS_SOURCE, "undeclared_field", index, raw)

    def _rows(
        self,
        index: int,
        record: str,
        event_id: str,
        leaves: Mapping[str, object],
        lists: Mapping[str, object],
        copy_index: int,
    ) -> bool:
        type_name = _event_value(text, leaves.get("type.name"), record, "type.name")
        if type_name not in EVENT_TYPES:  # another type, or none: new content
            raise _LeftOutError("type_outside_domain")
        period = _event_value(count, leaves.get("period"), record, "period")
        if period is None:
            raise _LeftOutError("no_period")
        if period not in PERIOD_IDS:
            raise _LeftOutError("period_outside_domain")
        timestamp = _event_value(clock_us, leaves.get("timestamp"), record, "timestamp")
        if timestamp is None:
            raise _LeftOutError("no_time")
        team_id = _event_value(integer_id_text, leaves.get("team.id"), record, "team.id")
        player_id = _event_value(integer_id_text, leaves.get("player.id"), record, "player.id")
        given_match = _event_value(integer_id_text, leaves.get("match_id"), record, "match_id")
        if given_match is not None and given_match != self.match.game_id:
            raise StatsbombFileError(EVENTS_SOURCE, record, "match_id", f"{given_match!r} is another match")
        if team_id is not None and team_id not in (self.match.home_team_id, self.match.away_team_id):
            raise StatsbombFileError(EVENTS_SOURCE, record, "team.id", f"{team_id!r} is not a team of the match")
        values = [_event_value(read, leaves.get(name), record, name) for name, read in _EVENT_READERS]
        reflect = team_id == self.match.away_team_id
        longer: list[str] = []  # the locations with more values than their path declares: new content

        def location(value: object, field: str) -> list[float] | None:
            found = _location(value, record, field)
            if found is not None and len(found) > (3 if field in Z_PATHS else 2):
                longer.append(field)
            return found

        def position(value: object, field: str) -> tuple[float | None, float | None]:
            found = location(value, field)
            if found is None or team_id is None:
                return None, None
            return _oriented(found[0], found[1], reflect)

        start = location(leaves.get("location"), "location")
        x, y = position(leaves.get("location"), "location")
        ends = [path for path in END_LOCATION_PATHS if leaves.get(path) is not None]
        if len(ends) > 1:
            raise StatsbombFileError(EVENTS_SOURCE, record, ends[1], f"is a second end location (with {ends[0]})")
        end = location(leaves.get(ends[0]), ends[0]) if ends else None
        end_x, end_y = position(leaves.get(ends[0]), ends[0]) if ends else (None, None)
        z = {
            "location": start[2] if start and len(start) > 2 else None,
            "shot.end_location": end[2] if end and len(end) > 2 and ends[0] == "shot.end_location" else None,
        }
        key = (self.match.game_id, event_id, copy_index)
        freeze, new_freeze = _child_rows(
            lists.get(_SHOT_FREEZE_FRAME),
            _FREEZE_FRAME_READERS,
            _CHILD_NAMES[_SHOT_FREEZE_FRAME],
            key,
            record,
            _SHOT_FREEZE_FRAME,
            position,
        )
        lineup, new_lineup = _child_rows(
            lists.get(_TACTICS_LINEUP),
            _LINEUP_READERS,
            _CHILD_NAMES[_TACTICS_LINEUP],
            key,
            record,
            _TACTICS_LINEUP,
            None,
        )
        self.events.append((*key, index, period, timestamp, team_id, player_id, type_name, x, y, end_x, end_y, None))
        self.provider.append((*key, *values, *(z[path] for path in Z_PATHS)))
        self.freeze_frame_players.extend(freeze)
        self.lineup_players.extend(lineup)
        self.first_copy.setdefault(event_id, (copy_index, team_id))
        if copy_index == 0:  # only a first copy sets its period's bounds, as in tracking
            self.period_end_us[period] = max(self.period_end_us.get(period, 0), timestamp)
        if team_id is not None:
            self.teams_seen.add(team_id)
        if type_name == "Starting XI" and team_id is not None:
            ids = {row[_LINEUP_PLAYER_ID] for row in lineup}
            self.starters.setdefault(team_id, set()).update(str(i) for i in ids if i is not None)
        return new_freeze or new_lineup or bool(longer)


# ---------------------------------------------------------------------------------------------------- lineups


def _lineups_tables(
    lineups: Sequence[Mapping[str, object]], match: _Match, starters: Mapping[str, set[str]]
) -> dict[str, list[dict[str, object]]]:
    tables: dict[str, list[dict[str, object]]] = {
        name: []
        for name in (
            "players",
            "players_statsbomb",
            "player_positions_statsbomb",
            "player_cards_statsbomb",
            "team_formations_statsbomb",
            "team_lineup_events_statsbomb",
        )
    }
    names = {match.home_team_id: match.home_team, match.away_team_id: match.away_team}
    for t, team in enumerate(lineups):
        record = f"record {t}"

        def read(read: Callable[[object], object], value: object, field: str, record: str = record) -> object:
            return _read(read, value, LINEUPS_SOURCE, record, field)

        team_id = _required(integer_id_text, team.get("team_id"), LINEUPS_SOURCE, record, "team_id")
        if team_id not in names:
            raise StatsbombFileError(LINEUPS_SOURCE, record, "team_id", f"{team_id!r} is not a team of the match")
        if team.get("team_name") != names[team_id]:
            raise StatsbombFileError(
                LINEUPS_SOURCE, record, "team_name", f"{team.get('team_name')!r} is not the match name of its team"
            )
        team_key = {"game_id": match.game_id, "team_id": team_id}
        for p, item in enumerate(_list(team.get("lineup"), LINEUPS_SOURCE, record, "lineup")):
            where = f"lineup[{p}]"
            player = _object(item, LINEUPS_SOURCE, record, where)
            player_id = _required(
                integer_id_text, player.get("player_id"), LINEUPS_SOURCE, record, f"{where}.player_id"
            )
            key = {**team_key, "player_id": player_id}
            positions = _list(player.get("positions"), LINEUPS_SOURCE, record, f"{where}.positions")
            position_rows = []
            for i, raw in enumerate(positions):
                pos = _object(raw, LINEUPS_SOURCE, record, f"{where}.positions[{i}]")
                position_rows.append(
                    {
                        **key,
                        "index": i,
                        "position_id": read(integer_id_text, pos.get("position_id"), f"{where}.positions.position_id"),
                        "position": read(text, pos.get("position"), f"{where}.positions.position"),
                        "from": read(clock_us, pos.get("from"), f"{where}.positions.from"),
                        "to": read(clock_us, pos.get("to"), f"{where}.positions.to"),
                        "from_period": read(count, pos.get("from_period"), f"{where}.positions.from_period"),
                        "to_period": read(count, pos.get("to_period"), f"{where}.positions.to_period"),
                        "start_reason": read(code, pos.get("start_reason"), f"{where}.positions.start_reason"),
                        "end_reason": read(code, pos.get("end_reason"), f"{where}.positions.end_reason"),
                        "counterpart_id": read(
                            integer_id_text, pos.get("counterpart_id"), f"{where}.positions.counterpart_id"
                        ),
                        "counterpart_name": read(
                            text, pos.get("counterpart_name"), f"{where}.positions.counterpart_name"
                        ),
                    }
                )
            tables["player_positions_statsbomb"].extend(position_rows)
            for i, raw in enumerate(_list(player.get("cards"), LINEUPS_SOURCE, record, f"{where}.cards")):
                card = _object(raw, LINEUPS_SOURCE, record, f"{where}.cards[{i}]")
                tables["player_cards_statsbomb"].append(
                    {
                        **key,
                        "index": i,
                        "time": read(clock_us, card.get("time"), f"{where}.cards.time"),
                        "card_type": read(code, card.get("card_type"), f"{where}.cards.card_type"),
                        "reason": read(code, card.get("reason"), f"{where}.cards.reason"),
                        "period": read(count, card.get("period"), f"{where}.cards.period"),
                    }
                )
            first_position = position_rows[0]["position"] if position_rows else None
            tables["players"].append(
                {
                    **key,
                    "name": read(text, player.get("player_name"), f"{where}.player_name"),
                    "nickname": read(text, player.get("player_nickname"), f"{where}.player_nickname"),
                    "first_name": None,
                    "last_name": None,
                    "jersey_number": read(count, player.get("jersey_number"), f"{where}.jersey_number"),
                    "position": first_position,
                    "is_starter": player_id in starters.get(team_id, set()),
                    "minutes_played": None,
                    "minutes_ball_in_play": None,
                    "minutes_in_possession": None,
                    "minutes_out_possession": None,
                    "is_goalkeeper": any(row["position"] == "Goalkeeper" for row in position_rows),
                    "is_goalkeeper_source": "native",
                }
            )
            country = _sub(player.get("country"))
            stats = _sub(player.get("stats"))
            tables["players_statsbomb"].append(
                {
                    **key,
                    "country_id": read(integer_id_text, country.get("id"), f"{where}.country.id"),
                    "country_name": read(text, country.get("name"), f"{where}.country.name"),
                    "birth_date": read(day, player.get("birth_date"), f"{where}.birth_date"),
                    "gender": read(code, player.get("player_gender"), f"{where}.player_gender"),
                    "height": read(real, player.get("player_height"), f"{where}.player_height"),
                    "weight": read(real, player.get("player_weight"), f"{where}.player_weight"),
                    **{
                        name: read(count, stats.get(name), f"{where}.stats.{name}")
                        for name in (
                            "goals",
                            "assists",
                            "own_goals",
                            "penalties_scored",
                            "penalties_missed",
                            "penalties_saved",
                        )
                    },
                }
            )
        for i, raw in enumerate(_list(team.get("formations"), LINEUPS_SOURCE, record, "formations")):
            formation = _object(raw, LINEUPS_SOURCE, record, f"formations[{i}]")
            tables["team_formations_statsbomb"].append(
                {
                    **team_key,
                    "index": i,
                    "period": read(count, formation.get("period"), "formations.period"),
                    "timestamp": read(clock_us, formation.get("timestamp"), "formations.timestamp"),
                    "reason": read(code, formation.get("reason"), "formations.reason"),
                    "formation": read(integer_id_text, formation.get("formation"), "formations.formation"),
                }
            )
        for i, raw in enumerate(_list(team.get("events"), LINEUPS_SOURCE, record, "events")):
            event = _object(raw, LINEUPS_SOURCE, record, f"events[{i}]")
            tables["team_lineup_events_statsbomb"].append(
                {
                    **team_key,
                    "index": i,
                    "period": read(count, event.get("period"), "events.period"),
                    "timestamp": read(clock_us, event.get("timestamp"), "events.timestamp"),
                    "type": read(code, event.get("type"), "events.type"),
                    "outcome": read(text, event.get("outcome"), "events.outcome"),
                    "player_id": read(integer_id_text, event.get("player_id"), "events.player_id"),
                    "player_name": read(text, event.get("player_name"), "events.player_name"),
                }
            )
    return tables


# -------------------------------------------------------------------------------------------------------- 360


def _area_values(raw: object) -> list[float] | None:
    """The values of a published ``visible_area``, or ``None`` for a malformed one (not a list, an odd count, or a
    value that is not a number)."""
    if not isinstance(raw, list) or len(raw) % 2:
        return None
    values: list[float] = []
    for value in raw:
        try:
            number = real(value)
        except ValueError:
            return None
        if number is None:
            return None
        values.append(number)
    return values


def _three_sixty_rows(
    frames: Sequence[Mapping[str, object]],
    match: _Match,
    first_copy: Mapping[str, tuple[int, str | None]],
    pictures: Mapping[str, tuple[object, object]],
    left_out: LeftOutRows,
) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]], list[tuple[object, ...]]]:
    """The rows of the 360 frame records: one ``three_sixty_frames_statsbomb`` row per frame of an event with a row,
    its freeze-frame players and its area points.

    A frame of an event with no row goes to ``left_out`` with ``reference_not_held``: the released path counts such
    frames and never refuses the match (3 of 22 open matches ship a 360 file with no event of their events file). A
    second frame of one event goes to ``left_out`` with ``key_held_twice``. A malformed area keeps the frame's row,
    with no point rows, and the frame record goes to ``left_out`` with ``value_not_of_kind``. A player location with
    more than 2 values keeps ``x``, ``y``, and the record goes to ``left_out`` with ``undeclared_field`` (one
    ``left_out`` row per record, ``value_not_of_kind`` first). A frame of another match is a damaged file.

    ``pictures`` gives the direction and the marks of a record (``picture_teams``, ADR-146). ``teammate`` is always the
    event's own team. A record that shows another event's picture has no ``actor``. A record with no known direction
    has no positions and no marks, and goes to ``left_out`` with ``direction_not_known``.
    """
    states: list[tuple[object, ...]] = []
    players: list[tuple[object, ...]] = []
    areas: list[tuple[object, ...]] = []
    framed: set[str] = set()
    for f, frame in enumerate(frames):
        record = f"record {f}"
        event_id = _required(_text_id, frame.get("event_uuid"), THREE_SIXTY_SOURCE, record, "event_uuid")
        given_match = _read(integer_id_text, frame.get("match_id"), THREE_SIXTY_SOURCE, record, "match_id")
        if given_match is not None and given_match != match.game_id:
            raise StatsbombFileError(THREE_SIXTY_SOURCE, record, "match_id", f"{given_match!r} is another match")
        if event_id not in first_copy:
            left_out.add(THREE_SIXTY_SOURCE, "reference_not_held", f, frame)
            continue
        if event_id in framed:
            left_out.add(THREE_SIXTY_SOURCE, "key_held_twice", f, frame)
            continue
        framed.add(event_id)
        copy_index, own_team = first_copy[event_id]
        team_id, marks = (None if t is None else integer_id_text(t) for t in pictures.get(event_id, (None, None)))
        reflect = team_id == match.away_team_id
        key = (match.game_id, event_id, copy_index)

        def place(
            x: object,
            y: object,
            field: str,
            record: str = record,
            team_id: str | None = team_id,
            reflect: bool = reflect,
        ) -> tuple[float | None, float | None]:
            px = _required(real, x, THREE_SIXTY_SOURCE, record, field)
            py = _required(real, y, THREE_SIXTY_SOURCE, record, field)
            return (None, None) if team_id is None else _oriented(px, py, reflect)

        raw_area = frame.get("visible_area")
        longer = False  # a location with more than 2 values: new content
        if raw_area is None:
            state = "absent"
        elif raw_area == []:
            state = "empty"
        else:
            area = _area_values(raw_area)
            if area is None:
                state = "malformed"
            else:
                state = "published"
                for i in range(0, len(area), 2):
                    areas.append((*key, i // 2, *place(area[i], area[i + 1], "visible_area")))
        states.append((*key, state, team_id))
        for i, raw in enumerate(_list(frame.get("freeze_frame"), THREE_SIXTY_SOURCE, record, "freeze_frame")):
            where = f"freeze_frame[{i}]"
            player = _object(raw, THREE_SIXTY_SOURCE, record, where)
            location = player.get("location")
            if location is None:
                xy: tuple[float | None, float | None] = (None, None)
            elif isinstance(location, list) and len(location) >= 2:
                xy = place(location[0], location[1], f"{where}.location")
                longer |= len(location) > 2
            else:
                raise StatsbombFileError(
                    THREE_SIXTY_SOURCE, record, f"{where}.location", "is not a location of 2 or more numbers"
                )
            teammate, actor, keeper = (
                _read(flag, player.get(name), THREE_SIXTY_SOURCE, record, f"{where}.{name}")
                for name in ("teammate", "actor", "keeper")
            )
            if marks is None:
                teammate = None
            elif marks != own_team and teammate is not None:
                teammate = not teammate
            if team_id != own_team or marks != own_team:
                actor = None
            players.append((*key, i, *xy, teammate, actor, keeper))
        if state == "malformed":  # one left_out row per record: the reason that the record's row lacks a value
            left_out.add(THREE_SIXTY_SOURCE, "value_not_of_kind", f, frame)
        elif team_id is None and own_team is not None:
            left_out.add(THREE_SIXTY_SOURCE, "direction_not_known", f, frame)
        elif longer or undeclared(frame, DECLARED_THREE_SIXTY):
            left_out.add(THREE_SIXTY_SOURCE, "undeclared_field", f, frame)
    return states, players, areas


# ------------------------------------------------------------------------------------------------------------- map


def _table(rows: Sequence[tuple[object, ...]], declared: TableSchema) -> pa.Table:
    schema = declared.schema
    if not rows:
        return schema.empty_table()
    columns = list(zip(*rows, strict=True))
    return pa.Table.from_arrays([pa.array(c, type=f.type) for c, f in zip(columns, schema, strict=True)], schema=schema)


def _periods_table(match: _Match, period_end_us: Mapping[int, int]) -> pa.Table:
    rows = [
        {
            "game_id": match.game_id,
            "period_id": period,
            "start_frame_id": None,
            "end_frame_id": None,
            "start_timestamp": 0,
            "end_timestamp": end_us,
            "duration": end_us,
            "home_attacks_right": None,  # events give no direction of play per period
            "direction_source": None,
            "team_lists_swapped": False,  # a list swap cannot occur: the provider gives each player by its own id
            "zero_source": "period_clock",
        }
        for period, end_us in sorted(period_end_us.items())
    ]
    return pa.Table.from_pylist(rows, schema=PERIODS.schema)


def map_match(
    meta: Mapping[str, object],
    events: Sequence[Mapping[str, object]],
    lineups: Sequence[Mapping[str, object]] | None = None,
    three_sixty: Sequence[Mapping[str, object]] | None = None,
) -> MatchTables:
    """Map one StatsBomb match: the match object, the event records, and the lineups and 360 records where held, in;
    each typed table, checked, and the report out.

    Raises:
        StatsbombFileError: for a damaged file (the module rules).
        IngestCheckError: for a table that fails one of the four checks.
    """
    match = _match(meta)
    left_out = LeftOutRows(match.game_id)
    if undeclared(meta, DECLARED_MATCH):
        left_out.add(MATCH_SOURCE, "undeclared_field", 0, meta)
    state = _Events(match, left_out, [], [], [], [], {}, {}, {}, set())
    copies: Counter[str] = Counter()
    for index, record in enumerate(events):
        state.add(index, record, copies)
    if match.home_team_id not in state.teams_seen:
        raise StatsbombFileError(
            MATCH_SOURCE, "match", "home_team_id", f"{match.home_team_id!r} is no team of the events: another match"
        )
    players_rows: dict[str, list[dict[str, object]]] = {}
    if lineups is not None:
        for i, team in enumerate(lineups):
            if undeclared(team, DECLARED_LINEUP_TEAM):
                left_out.add(LINEUPS_SOURCE, "undeclared_field", i, team)
        players_rows = _lineups_tables(lineups, match, state.starters)
    frame_states, freeze_frames, visible_areas = _three_sixty_rows(
        three_sixty or (), match, state.first_copy, picture_teams(three_sixty or (), events), left_out
    )
    teams, teams_statsbomb = _teams_tables(meta, match)
    persons, persons_statsbomb = _persons_tables(meta, match, left_out)

    def rows_of(name: str, declared: TableSchema) -> pa.Table:
        return pa.Table.from_pylist(players_rows.get(name, []), schema=declared.schema)

    tables: dict[str, pa.Table] = {
        "metadata": _metadata_table(meta, match),
        "teams": teams,
        "players": rows_of("players", PLAYERS),
        "persons": persons,
        "periods": _periods_table(match, state.period_end_us),
        "events": _table(state.events, EVENTS),
        "tracking": TRACKING.schema.empty_table(),
        "tracking_repeats": TRACKING_REPEATS.schema.empty_table(),
        "tracking_unidentified": TRACKING_UNIDENTIFIED.schema.empty_table(),  # each player by its own id
        "tracking_absent": TRACKING_ABSENT.schema.empty_table(),  # no tracking: no frame of the off-pitch mark
        "officials_tracking": OFFICIALS_TRACKING.schema.empty_table(),
        "events_statsbomb": _table(state.provider, EVENTS_STATSBOMB),
        "shot_freeze_frame_players_statsbomb": _table(state.freeze_frame_players, SHOT_FREEZE_FRAME_PLAYERS_STATSBOMB),
        "tactics_lineup_players_statsbomb": _table(state.lineup_players, TACTICS_LINEUP_PLAYERS_STATSBOMB),
        "three_sixty_frames_statsbomb": _table(frame_states, THREE_SIXTY_FRAMES_STATSBOMB),
        "freeze_frames_statsbomb": _table(freeze_frames, FREEZE_FRAMES_STATSBOMB),
        "visible_areas_statsbomb": _table(visible_areas, VISIBLE_AREAS_STATSBOMB),
        "match_information_statsbomb": _match_information_table(meta, match),
        "teams_statsbomb": teams_statsbomb,
        "persons_statsbomb": persons_statsbomb,
        "players_statsbomb": rows_of("players_statsbomb", PLAYERS_STATSBOMB),
        "player_positions_statsbomb": rows_of("player_positions_statsbomb", PLAYER_POSITIONS_STATSBOMB),
        "player_cards_statsbomb": rows_of("player_cards_statsbomb", PLAYER_CARDS_STATSBOMB),
        "team_formations_statsbomb": rows_of("team_formations_statsbomb", TEAM_FORMATIONS_STATSBOMB),
        "team_lineup_events_statsbomb": rows_of("team_lineup_events_statsbomb", TEAM_LINEUP_EVENTS_STATSBOMB),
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
        EVENTS_STATSBOMB,
        SHOT_FREEZE_FRAME_PLAYERS_STATSBOMB,
        TACTICS_LINEUP_PLAYERS_STATSBOMB,
        THREE_SIXTY_FRAMES_STATSBOMB,
        FREEZE_FRAMES_STATSBOMB,
        VISIBLE_AREAS_STATSBOMB,
        MATCH_INFORMATION_STATSBOMB,
        TEAMS_STATSBOMB,
        PERSONS_STATSBOMB,
        PLAYERS_STATSBOMB,
        PLAYER_POSITIONS_STATSBOMB,
        PLAYER_CARDS_STATSBOMB,
        TEAM_FORMATIONS_STATSBOMB,
        TEAM_LINEUP_EVENTS_STATSBOMB,
        LEFT_OUT,
    )
    check_tables(tables, {t.name: t for t in declared}, PROVIDER, {"events": {"type": EVENT_TYPES}})
    report = IngestReport(
        records_read=len(events) + (len(lineups) if lineups is not None else 0) + len(three_sixty or ()) + 1,
        rows_written={name: table.num_rows for name, table in tables.items()},
        left_out=left_out.counts(),
    )
    return MatchTables(tables=tables, report=report)
