"""The DFL match information map: the match information file and the delivery facts of the three files, in
``match_information_dfl``, ``persons`` and ``players_dfl`` (ADR-142).

Each attribute of the match information file has one home: a column of a common table (``metadata``, ``teams``,
``players``, ``persons``), a column of ``match_information_dfl`` (one row per match) or of ``players_dfl`` (one row
per player), or, for new content, a ``left_out`` row. :data:`INFO_HOMES` names the home of each declared
attribute. The rules:

- The declared structure is :data:`INFO_ELEMENTS`: each element path and its declared attributes.
- New content (an element, attribute or non-whitespace text that the declared structure does not know) goes to
  ``left_out`` (source ``dfl_match_information``, ``undeclared_field``, ``record_index`` the element's place in the
  file in document order, the root first at 0). A person (``Player``, ``Trainer``, ``Official``, ``Referee``) keeps
  its row and goes whole. An undeclared element goes whole, with no row. Any other declared element gives its tag,
  attributes and text. The match goes on.
- A value that does not read as its kind is a damaged file (:class:`DflFileError`), and so is a person with no
  ``PersonId``. So is a declared element that the file holds more than once in one parent, other than ``Team`` and
  the persons (each other element is one per parent in each held file), and a second team of one ``Role``.
- Ids keep their text, but ``DlProviderId``, which is written in the integer form (each held value is an integer
  spelling, as ``EventId``). A value with no integer form is set aside as an event id is: the column is null, and
  ``General`` goes to ``left_out`` (reason ``id_not_integer``, its tag, attributes and text); the match goes on.
- A player is a row of ``players`` (and of ``players_dfl``, which holds ``TeamLeader``). Each other person is a
  row of the common ``persons``: a ``Trainer`` is a ``coach``, an ``Official`` a ``team_official``, a ``Referee`` a
  ``referee`` (no ``team_id``).
- The team attributes with no common home are columns ``home_*`` and ``away_*`` of the match information row: the
  DFL ``Role`` ``guest`` is ``away``, as in ``teams.ground``.
- The delivery facts of each file are columns ``match_information_*``, ``events_*`` and ``positions_*`` of the
  match information row; a match with no positions file has null ``positions_*`` columns.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from types import MappingProxyType

import pyarrow as pa

from silly_kicks.ingest.dfl._errors import DflFileError
from silly_kicks.ingest.dfl._read import DflEvents, DflMatchInformation, DflPositions
from silly_kicks.ingest.dfl._values import _count, _flag, _instant_us, _real
from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text
from silly_kicks.ingest.report import LeftOutRows
from silly_kicks.ingest.schema import PERSONS, IdForm, Kind, TableSchema, column, register_provider_table

__all__ = ["INFO_ELEMENTS", "INFO_HOMES", "MATCH_INFORMATION_DFL", "PLAYERS_DFL"]

_INFO_SOURCE = "dfl_match_information"
_MI = "PutDataRequest/MatchInformation"
_TEAM = f"{_MI}/Teams/Team"
_PERSON = ("PersonId", "Role", "FirstName", "LastName", "Shortname")
_DELIVERY = ("RequestId", "MessageTime", "TransmissionComplete", "TransmissionSuspended")

INFO_ELEMENTS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "PutDataRequest": frozenset(_DELIVERY),
        _MI: frozenset(),
        f"{_MI}/General": frozenset(
            {
                "TypeOfSport",
                "CompetitionName",
                "CompetitionId",
                "Host",
                "Type",
                "MatchDay",
                "Season",
                "SeasonId",
                "PlannedKickoffTime",
                "KickoffTime",
                "MatchId",
                "DlProviderId",
                "MatchTitle",
                "HomeTeamName",
                "HomeTeamId",
                "GuestTeamName",
                "GuestTeamId",
                "Result",
            }
        ),
        f"{_MI}/Environment": frozenset(
            {
                "Country",
                "StadiumId",
                "StadiumName",
                "StadiumAddress",
                "NeutralVenue",
                "Roof",
                "Floodlight",
                "Temperature",
                "AirHumidity",
                "AirPressure",
                "PitchErosion",
                "NumberOfSpectators",
                "StadiumCapacity",
                "Precipitation",
                "SoldOut",
                "PitchX",
                "PitchY",
            }
        ),
        f"{_MI}/Teams": frozenset(),
        _TEAM: frozenset(
            {
                "TeamId",
                "TeamName",
                "Role",
                "PlayerShirtType",
                "PlayerShirtMainColor",
                "PlayerShirtSecondaryColor",
                "PlayerShirtNumberColor",
                "LineUp",
            }
        ),
        f"{_TEAM}/Players": frozenset(),
        f"{_TEAM}/Players/Player": frozenset(
            {
                "PersonId",
                "ShirtNumber",
                "FirstName",
                "LastName",
                "Shortname",
                "Starting",
                "PlayingPosition",
                "TeamLeader",
            }
        ),
        f"{_TEAM}/TrainerStaff": frozenset(),
        f"{_TEAM}/TrainerStaff/Trainer": frozenset(_PERSON),
        f"{_TEAM}/OfficialStaff": frozenset(),
        f"{_TEAM}/OfficialStaff/Official": frozenset(_PERSON),
        f"{_MI}/Referees": frozenset(),
        f"{_MI}/Referees/Referee": frozenset(_PERSON),
        f"{_MI}/OtherGameInformation": frozenset(
            {"TotalTimeFirstHalf", "TotalTimeSecondHalf", "PlayingTimeFirstHalf", "PlayingTimeSecondHalf"}
        ),
    }
)
"""The declared structure of the DFL match information file: each element path and its declared attributes."""

_PERSON_KINDS: Mapping[str, str] = MappingProxyType(
    {
        f"{_TEAM}/Players/Player": "player",
        f"{_TEAM}/TrainerStaff/Trainer": "coach",
        f"{_TEAM}/OfficialStaff/Official": "team_official",
        f"{_MI}/Referees/Referee": "referee",
    }
)
_REPEATED = frozenset({_TEAM, *_PERSON_KINDS})
"""The declared elements that a parent holds more than once (the two teams; the persons); each other is one per
parent."""

# The match information row: (column, element path, attribute, kind). The team columns repeat for home and away.
_ROW_COLUMNS: tuple[tuple[str, str, str, Kind], ...] = (
    ("type_of_sport", f"{_MI}/General", "TypeOfSport", Kind.TEXT),
    ("competition_name", f"{_MI}/General", "CompetitionName", Kind.TEXT),
    ("competition_id", f"{_MI}/General", "CompetitionId", Kind.ID),
    ("host", f"{_MI}/General", "Host", Kind.TEXT),
    ("competition_type", f"{_MI}/General", "Type", Kind.TEXT),
    ("match_day", f"{_MI}/General", "MatchDay", Kind.COUNT),
    ("season", f"{_MI}/General", "Season", Kind.TEXT),
    ("season_id", f"{_MI}/General", "SeasonId", Kind.ID),
    ("planned_kickoff_time", f"{_MI}/General", "PlannedKickoffTime", Kind.INSTANT),
    ("kickoff_time", f"{_MI}/General", "KickoffTime", Kind.INSTANT),
    ("dl_provider_id", f"{_MI}/General", "DlProviderId", Kind.ID),
    ("match_title", f"{_MI}/General", "MatchTitle", Kind.TEXT),
    ("result", f"{_MI}/General", "Result", Kind.TEXT),
    ("country", f"{_MI}/Environment", "Country", Kind.TEXT),
    ("stadium_id", f"{_MI}/Environment", "StadiumId", Kind.ID),
    ("stadium_name", f"{_MI}/Environment", "StadiumName", Kind.TEXT),
    ("stadium_address", f"{_MI}/Environment", "StadiumAddress", Kind.TEXT),
    ("neutral_venue", f"{_MI}/Environment", "NeutralVenue", Kind.FLAG),
    ("roof", f"{_MI}/Environment", "Roof", Kind.TEXT),
    ("floodlight", f"{_MI}/Environment", "Floodlight", Kind.TEXT),
    ("temperature", f"{_MI}/Environment", "Temperature", Kind.REAL),
    ("air_humidity", f"{_MI}/Environment", "AirHumidity", Kind.REAL),
    ("air_pressure", f"{_MI}/Environment", "AirPressure", Kind.REAL),
    ("pitch_erosion", f"{_MI}/Environment", "PitchErosion", Kind.TEXT),
    ("number_of_spectators", f"{_MI}/Environment", "NumberOfSpectators", Kind.COUNT),
    ("stadium_capacity", f"{_MI}/Environment", "StadiumCapacity", Kind.COUNT),
    ("precipitation", f"{_MI}/Environment", "Precipitation", Kind.TEXT),
    ("sold_out", f"{_MI}/Environment", "SoldOut", Kind.FLAG),
    ("total_time_first_half", f"{_MI}/OtherGameInformation", "TotalTimeFirstHalf", Kind.TIME),
    ("total_time_second_half", f"{_MI}/OtherGameInformation", "TotalTimeSecondHalf", Kind.TIME),
    ("playing_time_first_half", f"{_MI}/OtherGameInformation", "PlayingTimeFirstHalf", Kind.TIME),
    ("playing_time_second_half", f"{_MI}/OtherGameInformation", "PlayingTimeSecondHalf", Kind.TIME),
    ("match_information_request_id", "PutDataRequest", "RequestId", Kind.ID),
    ("match_information_message_time", "PutDataRequest", "MessageTime", Kind.INSTANT),
    ("match_information_transmission_complete", "PutDataRequest", "TransmissionComplete", Kind.FLAG),
    ("match_information_transmission_suspended", "PutDataRequest", "TransmissionSuspended", Kind.FLAG),
)
_TEAM_COLUMNS: tuple[tuple[str, str, Kind], ...] = (
    ("player_shirt_type", "PlayerShirtType", Kind.TEXT),
    ("player_shirt_main_color", "PlayerShirtMainColor", Kind.TEXT),
    ("player_shirt_secondary_color", "PlayerShirtSecondaryColor", Kind.TEXT),
    ("player_shirt_number_color", "PlayerShirtNumberColor", Kind.TEXT),
    ("line_up", "LineUp", Kind.TEXT),
)
# The delivery facts of the events and positions files: (column, file, element, attribute, kind).
_DELIVERY_COLUMNS: tuple[tuple[str, str, str, str, Kind], ...] = (
    ("events_data_status", "events", "PutDataRequest", "DataStatus", Kind.TEXT),
    ("events_message_time", "events", "PutDataRequest", "MessageTime", Kind.INSTANT),
    ("events_transmission_complete", "events", "PutDataRequest", "TransmissionComplete", Kind.FLAG),
    ("events_transmission_suspended", "events", "PutDataRequest", "TransmissionSuspended", Kind.FLAG),
    ("positions_request_id", "positions", "PutDataRequest", "RequestId", Kind.ID),
    ("positions_message_time", "positions", "PutDataRequest", "MessageTime", Kind.INSTANT),
    ("positions_transmission_complete", "positions", "PutDataRequest", "TransmissionComplete", Kind.FLAG),
    ("positions_transmission_suspended", "positions", "PutDataRequest", "TransmissionSuspended", Kind.FLAG),
    ("positions_event_time", "positions", "Positions", "EventTime", Kind.INSTANT),
)


_INTEGER_IDS = frozenset({"dl_provider_id"})
"""The id columns in the integer form: each held value is an integer spelling (`id_probe.log`, the 7 matches)."""


def _id_column(name: str, kind: Kind) -> pa.Field:
    if kind is Kind.ID:
        return column(name, kind, nullable=True, id_form=IdForm.INTEGER if name in _INTEGER_IDS else IdForm.TEXT)
    return column(name, kind, nullable=True)


MATCH_INFORMATION_DFL: TableSchema = register_provider_table(
    TableSchema(
        name="match_information_dfl",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                *(_id_column(name, kind) for name, _, _, kind in _ROW_COLUMNS),
                *(
                    column(f"{ground}_{name}", kind, nullable=True)
                    for ground in ("home", "away")
                    for name, _, kind in _TEAM_COLUMNS
                ),
                *(_id_column(name, kind) for name, _, _, _, kind in _DELIVERY_COLUMNS),
            ]
        ),
        key=("game_id",),
    )
)
"""One row per DFL match: each match information and delivery fact that no common table holds, typed by its kind."""

PLAYERS_DFL: TableSchema = register_provider_table(
    TableSchema(
        name="players_dfl",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                column("player_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                column("team_leader", Kind.FLAG, nullable=True),
            ]
        ),
        key=("game_id", "player_id"),
    )
)
"""One row per player of ``players``: the DFL player attribute that ``players`` does not hold."""

_HOMES: dict[str, str] = {
    "PutDataRequest@RequestId": "match_information_dfl.match_information_request_id",
    f"{_MI}/General@MatchId": "metadata.game_id",
    f"{_MI}/General@HomeTeamName": "metadata.home_team",
    f"{_MI}/General@HomeTeamId": "metadata.home_team_id",
    f"{_MI}/General@GuestTeamName": "metadata.away_team",
    f"{_MI}/General@GuestTeamId": "metadata.away_team_id",
    f"{_MI}/Environment@PitchX": "metadata.pitch_length",
    f"{_MI}/Environment@PitchY": "metadata.pitch_width",
    f"{_TEAM}@TeamId": "teams.team_id",
    f"{_TEAM}@TeamName": "teams.name",
    f"{_TEAM}@Role": "teams.ground",
    f"{_TEAM}/Players/Player@PersonId": "players.player_id",
    f"{_TEAM}/Players/Player@ShirtNumber": "players.jersey_number",
    f"{_TEAM}/Players/Player@FirstName": "players.first_name",
    f"{_TEAM}/Players/Player@LastName": "players.last_name",
    f"{_TEAM}/Players/Player@Shortname": "players.nickname",
    f"{_TEAM}/Players/Player@Starting": "players.is_starter",
    f"{_TEAM}/Players/Player@PlayingPosition": "players.position",
    f"{_TEAM}/Players/Player@TeamLeader": "players_dfl.team_leader",
}
_HOMES.update({f"{path}@{attribute}": f"match_information_dfl.{name}" for name, path, attribute, _ in _ROW_COLUMNS})
_HOMES.update(
    {f"{_TEAM}@{attribute}": f"match_information_dfl.home_{name}/away_{name}" for name, attribute, _ in _TEAM_COLUMNS}
)
for _path in (f"{_TEAM}/TrainerStaff/Trainer", f"{_TEAM}/OfficialStaff/Official", f"{_MI}/Referees/Referee"):
    _HOMES.update(
        {
            f"{_path}@PersonId": "persons.person_id",
            f"{_path}@Role": "persons.role",
            f"{_path}@FirstName": "persons.first_name",
            f"{_path}@LastName": "persons.last_name",
            f"{_path}@Shortname": "persons.short_name",
        }
    )
INFO_HOMES: Mapping[str, str] = MappingProxyType(_HOMES)
"""The home of each declared attribute of the match information file (``element path@attribute`` → table.column).

``KickoffTime`` is also ``metadata.game_date`` (its date as the file writes it)."""


# ------------------------------------------------------------------------------------------------------ the values


def _ms_us(text: str | None) -> int | None:
    """A DFL duration in whole milliseconds, as whole microseconds."""
    value = _count(text)
    return None if value is None else value * 1000


_READERS: Mapping[Kind, Callable[[str | None], object]] = MappingProxyType(
    {
        Kind.TEXT: lambda text: text or None,
        Kind.ID: lambda text: text or None,
        Kind.COUNT: _count,
        Kind.REAL: _real,
        Kind.FLAG: _flag,
        Kind.TIME: _ms_us,
        Kind.INSTANT: lambda text: _instant_us(text) if text else None,
    }
)


def _read_value(attributes: Mapping[str, str], name: str, kind: Kind, source: str, record: str) -> object:
    """One attribute read as its kind: null where it is absent; :class:`DflFileError` where it does not read."""
    text = attributes.get(name)
    try:
        return _READERS[kind](text)
    except ValueError:
        raise DflFileError(source, record, name, f"{text!r} does not read as {kind.value}") from None


# --------------------------------------------------------------------------------------------- the document walk


def _elements(document: Mapping[str, object]) -> Iterator[tuple[int, str, Mapping[str, object]]]:
    """Each element of the document in document order: its place (the root at 0), its path and its record."""
    place = 0
    stack: list[tuple[str, Mapping[str, object]]] = [("", document)]
    while stack:
        parent, element = stack.pop()
        path = f"{parent}/{element['element']}" if parent else str(element["element"])
        yield place, path, element
        place += 1
        children = element.get("children")
        if isinstance(children, list):
            stack.extend((path, child) for child in reversed(children))


def _check_one_each(document: Mapping[str, object]) -> None:
    """A declared element held more than once in one parent (``Team`` and the persons aside), or a second team of
    one ``Role``, is a damaged file: the match information row has one value for each of its attributes."""
    roles: set[str] = set()
    for _, path, element in _elements(document):
        children = element.get("children")
        tags = [str(child["element"]) for child in children] if isinstance(children, list) else []
        for tag in sorted(set(tags)):
            child_path = f"{path}/{tag}"
            if tags.count(tag) > 1 and child_path in INFO_ELEMENTS and child_path not in _REPEATED:
                raise DflFileError(_INFO_SOURCE, tag, tag, f"is held {tags.count(tag)} times in {path}: one per file")
        if path == _TEAM:
            role = element["attributes"].get("Role", "")  # type: ignore[union-attr]
            if role in roles:
                raise DflFileError(_INFO_SOURCE, "Team", "Role", f"{role!r} is the Role of two teams")
            roles.add(role)


def _set_aside(document: Mapping[str, object], left_out: LeftOutRows, taken: set[int]) -> None:
    """Send the new content of the match information file to ``left_out`` (the module rules); an element whose
    place is in ``taken`` already has its row (``id_not_integer``, which holds its head)."""
    under: list[str] = []  # the path of an element that went whole: its descendants have no row of their own
    for place, path, element in _elements(document):
        while under and not path.startswith(under[-1] + "/"):
            under.pop()
        if under:
            continue
        declared = INFO_ELEMENTS.get(path)
        attributes = element["attributes"]
        new = declared is None or bool(set(attributes) - declared) or "text" in element  # type: ignore[arg-type]
        if path in _PERSON_KINDS:
            new = new or any(f"{path}/{c['element']}" not in INFO_ELEMENTS for c in element.get("children", []))  # type: ignore[union-attr]
        if not new:
            continue
        if place in taken:
            continue
        if declared is None or path in _PERSON_KINDS:
            left_out.add(_INFO_SOURCE, "undeclared_field", place, element)
            under.append(path)
        else:
            head = {key: value for key, value in element.items() if key != "children"}
            left_out.add(_INFO_SOURCE, "undeclared_field", place, head)


# ------------------------------------------------------------------------------------------------------- the tables


def match_information_table(
    info: DflMatchInformation,
    events: DflEvents,
    positions: DflPositions | None,
    game_id: str,
    left_out: LeftOutRows,
) -> pa.Table:
    """The one ``match_information_dfl`` row of a match; the file's new content goes to ``left_out``."""
    _check_one_each(info.document)
    found: dict[str, Mapping[str, str]] = {}
    heads: dict[str, tuple[int, dict[str, object]]] = {}
    teams: dict[str, Mapping[str, str]] = {}
    for place, path, element in _elements(info.document):
        attributes: Mapping[str, str] = element["attributes"]  # type: ignore[assignment]
        if path == _TEAM:
            ground = {"home": "home", "guest": "away"}.get(attributes.get("Role", ""))
            if ground is not None:  # a Role other than home or guest is damage: teams checks it
                teams[ground] = attributes
        else:
            found[path] = attributes  # one per file: _check_one_each
            heads[path] = (place, {key: value for key, value in element.items() if key != "children"})
    row: dict[str, object] = {"game_id": game_id}
    set_aside: set[int] = set()
    for name, path, attribute, kind in _ROW_COLUMNS:
        record = path.rsplit("/", 1)[-1]
        if name in _INTEGER_IDS:  # an id with no integer form is set aside, as an event id is
            try:
                row[name] = integer_id_text(found.get(path, {}).get(attribute) or None)
            except IdNotIntegerError:
                row[name] = None
                place, head = heads[path]
                left_out.add(_INFO_SOURCE, "id_not_integer", place, head)
                set_aside.add(place)
            continue
        row[name] = _read_value(found.get(path, {}), attribute, kind, _INFO_SOURCE, record)
    _set_aside(info.document, left_out, set_aside)
    for ground, attributes in (("home", teams.get("home", {})), ("away", teams.get("away", {}))):
        for name, attribute, kind in _TEAM_COLUMNS:
            row[f"{ground}_{name}"] = _read_value(attributes, attribute, kind, _INFO_SOURCE, f"Team {ground}")
    files: dict[str, tuple[str, dict[str, Mapping[str, str]]]] = {
        "events": ("dfl_events", {"PutDataRequest": events.root.get("attributes", {})}),  # type: ignore[dict-item]
        "positions": (
            "dfl_positions",
            {}
            if positions is None
            else {
                "PutDataRequest": positions.root.get("attributes", {}),  # type: ignore[dict-item]
                "Positions": positions.positions[0][1]["attributes"] if positions.positions else {},  # type: ignore[dict-item]
            },
        ),
    }
    for name, file, element, attribute, kind in _DELIVERY_COLUMNS:
        source, elements = files[file]
        row[name] = _read_value(elements.get(element, {}), attribute, kind, source, element)
    return pa.Table.from_pylist([row], schema=MATCH_INFORMATION_DFL.schema)


def persons_tables(info: DflMatchInformation, game_id: str) -> tuple[pa.Table, pa.Table]:
    """The ``persons`` rows (each person who is not a player) and the ``players_dfl`` rows of the match
    information file, in file order."""
    persons: list[dict[str, object]] = []
    players: list[dict[str, object]] = []
    team_id: str | None = None
    for place, path, element in _elements(info.document):
        attributes: Mapping[str, str] = element["attributes"]  # type: ignore[assignment]
        if path == _TEAM:
            team_id = attributes.get("TeamId") or None
            continue
        kind = _PERSON_KINDS.get(path)
        if kind is None:
            continue
        record = f"{element['element']} {place}"
        person = attributes.get("PersonId")
        if not person:
            raise DflFileError(_INFO_SOURCE, record, "PersonId", "has no value (the key)")
        if kind == "player":
            leader = _read_value(attributes, "TeamLeader", Kind.FLAG, _INFO_SOURCE, record)
            players.append({"game_id": game_id, "player_id": person, "team_leader": leader})
            continue
        persons.append(
            {
                "game_id": game_id,
                "person_id": person,
                "person_kind": kind,
                "team_id": None if kind == "referee" else team_id,
                "role": attributes.get("Role") or None,
                "first_name": attributes.get("FirstName") or None,
                "last_name": attributes.get("LastName") or None,
                "short_name": attributes.get("Shortname") or None,
            }
        )
    return pa.Table.from_pylist(persons, schema=PERSONS.schema), pa.Table.from_pylist(
        players, schema=PLAYERS_DFL.schema
    )


def declared_paths() -> Sequence[str]:
    """Each declared ``element path@attribute`` of the match information file, sorted."""
    return sorted(f"{path}@{attribute}" for path, attributes in INFO_ELEMENTS.items() for attribute in attributes)
