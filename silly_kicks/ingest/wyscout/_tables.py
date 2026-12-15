"""The Wyscout provider tables (ADR-142): each held field of the matches, events, players, teams, competitions, coaches
and referees files of the Wyscout v2 public set that no common table holds has one typed home here.

A column of a source field is named by its path in the source record (``scoreHT``, ``birthArea.id``); a field of a
shared file read for a match is named by its path under the record's kind (``competition.name``).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import pyarrow as pa

from silly_kicks.ingest._provider_paths import event_key_columns, given_name
from silly_kicks.ingest.schema import PERSON_KINDS, IdForm, Kind, TableSchema, column, register_provider_table

__all__ = [
    "DURATION_COLUMN",
    "DURATION_PERIODS",
    "EVENTS_WYSCOUT",
    "EVENTS_WYSCOUT_TAGS",
    "EVENT_CODE_PAIRS",
    "EVENT_TYPES",
    "FORMATION_LISTS",
    "MATCH_INFORMATION_WYSCOUT",
    "PERIOD_CODES",
    "PERSONS_WYSCOUT",
    "PLACEHOLDER_SLOTS",
    "PLAYERS_WYSCOUT",
    "SUBSTITUTIONS_WYSCOUT",
    "TEAMS_WYSCOUT",
]

_BY = IdForm.BY_PROVIDER
_INT = IdForm.INTEGER

PERIOD_CODES: Mapping[str, int] = MappingProxyType({"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5})
"""The ``matchPeriod`` map (the map of kloppy 3.19.1 ``wyscout_periods.py``). Another code has no row:
``left_out`` holds the record (``period_outside_domain``)."""

DURATION_PERIODS: Mapping[str, frozenset[int]] = MappingProxyType(
    {
        "Regular": frozenset({1, 2}),
        "ExtraTime": frozenset({1, 2, 3, 4}),
        "Penalties": frozenset({1, 2, 3, 4, 5}),
    }
)
"""The periods of a match by its ``duration``. The periods with an event row must be these; else the files are
damaged (held: 1,931 ``Regular``, 3 ``ExtraTime`` and 7 ``Penalties`` matches, each in agreement)."""

DURATION_COLUMN = given_name("duration", Kind.CODE)
"""The column of the match ``duration`` code: ``duration_given`` (``periods.duration`` is a time)."""

EVENT_CODE_PAIRS: tuple[tuple[int, int], ...] = (
    *((1, s) for s in (10, 11, 12, 13)),
    *((2, s) for s in range(20, 28)),
    *((3, s) for s in range(30, 37)),
    (4, 40),
    (5, 50),
    (5, 51),
    (6, 60),
    (7, 70),
    (7, 71),
    (7, 72),
    *((8, s) for s in range(80, 87)),
    (9, 90),
    (9, 91),
    (10, 100),
)
"""The 36 (``eventId``, ``subEventId``) pairs of the Wyscout v2 code list (``eventid2name.csv``), by their numbers."""

EVENT_TYPES: frozenset[str] = frozenset({*(f"{e}/{s}" for e, s in EVENT_CODE_PAIRS), "6"})
"""The domain of ``events.type`` for Wyscout: ``<eventId>/<subEventId>`` for each pair of the code list, and ``6`` for
an offside, which the files give with no sub-event (held: 8,182 of 8,182 offsides; the list's ``6/60`` is in no
record). A record of another pair, or with no ``eventId``, has no row: ``left_out`` holds it (``type_outside_domain``).
"""

FORMATION_LISTS: tuple[str, ...] = ("lineup", "bench")
"""The two player lists of a team's ``formation``: the starters and the bench."""

PLACEHOLDER_SLOTS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("2", "21", "end"),
        ("2", "22", "end"),
        ("2", "23", "end"),
        ("2", "24", "end"),
        ("2", "25", "end"),
        ("2", "26", "end"),
        ("2", "27", "end"),
        ("3", "33", "end"),
        ("3", "34", "start"),
        ("4", "40", "start"),
        ("5", "50", "end"),
        ("5", "51", "start"),
        ("5", "51", "end"),
        ("6", "", "end"),
        ("9", "90", "start"),
        ("9", "91", "start"),
        ("10", "100", "end"),
    }
)
"""The position slots that hold no position: ``(eventId, subEventId, slot)``, with ``""`` for the empty
``subEventId`` and ``slot`` ``"start"`` (``positions[0]``) or ``"end"`` (``positions[1]``). These are the 17 slots
whose every present value is a placeholder in the public set (exactly (0, 0) or (100, 100)). The rule is by the code
pair only, whatever the value: the ``events`` row has a null start or end, and ``events_wyscout`` keeps the two given
numbers (``given_start_*``, ``given_end_*``). A slot not listed keeps each value as given, an exact corner included (a
corner kick starts at a real corner flag)."""


def _game() -> pa.Field:
    return column("game_id", Kind.ID, nullable=False, id_form=_BY)


def _area(prefix: str) -> list[pa.Field]:
    return [
        column(f"{prefix}.id", Kind.ID, nullable=True, id_form=_INT),
        column(f"{prefix}.alpha2code", Kind.CODE, nullable=True),
        column(f"{prefix}.alpha3code", Kind.CODE, nullable=True),
        column(f"{prefix}.name", Kind.TEXT, nullable=True),
    ]


EVENTS_WYSCOUT: TableSchema = register_provider_table(
    TableSchema(
        name="events_wyscout",
        schema=pa.schema(
            [
                *event_key_columns(),
                column("eventId", Kind.ID, nullable=True, id_form=_INT),
                column("subEventId", Kind.ID, nullable=True, id_form=_INT),
                column("eventName", Kind.TEXT, nullable=True),
                column("subEventName", Kind.TEXT, nullable=True),
                column("matchPeriod", Kind.CODE, nullable=True),
                column("given_start_x", Kind.REAL, nullable=True),
                column("given_start_y", Kind.REAL, nullable=True),
                column("given_end_x", Kind.REAL, nullable=True),
                column("given_end_y", Kind.REAL, nullable=True),
            ]
        ),
        key=("game_id", "event_id", "copy_index"),
    )
)
"""One row per Wyscout event record in ``events``: the code pair as given (``subEventId`` null where the file gives
the empty text), the two labels as given, the period code as given, and the given numbers of each slot of
:data:`PLACEHOLDER_SLOTS` that the record holds (``given_start_x``, ``given_start_y``, ``given_end_x``,
``given_end_y``: the source numbers, 0 to 100 in the acting team's frame, y down), null on each other slot."""

EVENTS_WYSCOUT_TAGS: TableSchema = register_provider_table(
    TableSchema(
        name="events_wyscout_tags",
        schema=pa.schema([*event_key_columns(), column("tag_id", Kind.ID, nullable=False, id_form=_INT)]),
        key=("game_id", "event_id", "copy_index", "tag_id"),
    )
)
"""One row per tag of an event record in ``events``. A tag holds no value, so its row is its flag."""

MATCH_INFORMATION_WYSCOUT: TableSchema = register_provider_table(
    TableSchema(
        name="match_information_wyscout",
        schema=pa.schema(
            [
                _game(),
                column("competitionId", Kind.ID, nullable=False, id_form=_INT),
                column("seasonId", Kind.ID, nullable=True, id_form=_INT),
                column("roundId", Kind.ID, nullable=True, id_form=_INT),
                column("gameweek", Kind.COUNT, nullable=True),
                column("groupName", Kind.TEXT, nullable=True),
                column("label", Kind.TEXT, nullable=True),
                column("venue", Kind.TEXT, nullable=True),
                column("status", Kind.CODE, nullable=True),
                column("winner", Kind.ID, nullable=True, id_form=_INT),
                column(DURATION_COLUMN, Kind.CODE, nullable=True, domain=frozenset(DURATION_PERIODS)),
                column("dateutc", Kind.INSTANT, nullable=True),
                column("utc_offset", Kind.CODE, nullable=True),
                column("competition.name", Kind.TEXT, nullable=True),
                column("competition.format", Kind.TEXT, nullable=True),
                column("competition.type", Kind.CODE, nullable=True),
                *_area("competition.area"),
            ]
        ),
        key=("game_id",),
    )
)
"""One row per match: the match record's fields that the common tables do not hold, and its competition's record.
``winner`` is null where the file gives 0 (a draw). ``dateutc`` is the kick-off instant (UTC, by the field
name and by the second signal: the ``date`` text with its offset names the same instant in each held match).
``utc_offset`` is that text's offset (``+01:00``), so ``dateutc`` and the offset give the local time again; the
``date`` text itself is a check, and a ``date`` whose instant is not ``dateutc`` is a damaged file."""

TEAMS_WYSCOUT: TableSchema = register_provider_table(
    TableSchema(
        name="teams_wyscout",
        schema=pa.schema(
            [
                _game(),
                column("team_id", Kind.ID, nullable=False, id_form=_BY),
                column("score", Kind.COUNT, nullable=True),
                column("scoreHT", Kind.COUNT, nullable=True),
                column("scoreET", Kind.COUNT, nullable=True),
                column("scoreP", Kind.COUNT, nullable=True),
                column("hasFormation", Kind.FLAG, nullable=True),
                column("coachId", Kind.ID, nullable=True, id_form=_INT),
                column("officialName", Kind.TEXT, nullable=True),
                column("city", Kind.TEXT, nullable=True),
                column("type", Kind.CODE, nullable=True),
                *_area("area"),
            ]
        ),
        key=("game_id", "team_id"),
    )
)
"""One row per team of ``teams``: the match record's ``teamsData`` fields and the teams file's fields that ``teams``
does not hold. ``coachId`` is null where the file gives 0."""

PLAYERS_WYSCOUT: TableSchema = register_provider_table(
    TableSchema(
        name="players_wyscout",
        schema=pa.schema(
            [
                _game(),
                column("team_id", Kind.ID, nullable=False, id_form=_BY),
                column("player_id", Kind.ID, nullable=False, id_form=_BY),
                column("formation_list", Kind.CODE, nullable=False, domain=FORMATION_LISTS),
                column("goals", Kind.COUNT, nullable=True),
                column("ownGoals", Kind.CODE, nullable=True),
                column("assists", Kind.COUNT, nullable=True),
                column("yellowCards", Kind.COUNT, nullable=True),
                column("redCards", Kind.COUNT, nullable=True),
                column("middleName", Kind.TEXT, nullable=True),
                column("birthDate", Kind.DATE, nullable=True),
                column("height", Kind.REAL, nullable=True),
                column("weight", Kind.REAL, nullable=True),
                column("foot", Kind.CODE, nullable=True),
                *_area("birthArea"),
                *_area("passportArea"),
                column("currentTeamId", Kind.ID, nullable=True, id_form=_INT),
                column("currentNationalTeamId", Kind.ID, nullable=True, id_form=_INT),
                column("role.code2", Kind.CODE, nullable=True),
                column("role.code3", Kind.CODE, nullable=True),
                column("role.name", Kind.TEXT, nullable=True),
            ]
        ),
        key=("game_id", "player_id"),
    )
)
"""One row per item of a team's ``formation.lineup`` and ``formation.bench``: the list that holds it
(``formation_list``), the item's statistics, and the players file's fields that ``players`` does not hold.

A bench player with no record in the players file (held: 23 bench items, none with an event in its match) is held
here only, with the players file's fields null, and has no ``players`` row: nothing in the files decides its keeper
flag.

The lineup statistics: ``goals`` and ``assists`` are counts; the text ``null`` reads as null and is not made
into 0, and ``assists`` is null where the item has no such field (held: 2,929 of the 3,098 assist tags belong to
players whose item has no ``assists``). ``yellowCards`` and ``redCards`` are the minute of the card, not a count; the
file's ``"0"`` is its code for no card and reads as null. ``ownGoals`` is a code as given: its value ``"2"`` is no
count (held: 7,025 of its 7,053 items have no own-goal tag). Where the list and the tags disagree (held: goals 8,
assists 9, yellow 21, red 3, own goals 1), both stay as given. In the players file, a ``height`` or ``weight`` of 0 and
the text ``null`` read as null; an area id of 0 names no area and reads as null."""

PERSONS_WYSCOUT: TableSchema = register_provider_table(
    TableSchema(
        name="persons_wyscout",
        schema=pa.schema(
            [
                _game(),
                column("person_kind", Kind.CODE, nullable=False, domain=frozenset(PERSON_KINDS)),
                column("person_id", Kind.ID, nullable=False, id_form=_BY),
                column("middleName", Kind.TEXT, nullable=True),
                column("birthDate", Kind.DATE, nullable=True),
                *_area("birthArea"),
                *_area("passportArea"),
                column("currentTeamId", Kind.ID, nullable=True, id_form=_INT),
            ]
        ),
        key=("game_id", "person_kind", "person_id"),
    )
)
"""One row per person of ``persons`` (the coaches and the referees of the match record): the coaches or referees
file's fields that ``persons`` does not hold, null for a person with no record in the file read, or with no file."""

SUBSTITUTIONS_WYSCOUT: TableSchema = register_provider_table(
    TableSchema(
        name="substitutions_wyscout",
        schema=pa.schema(
            [
                _game(),
                column("team_id", Kind.ID, nullable=False, id_form=_BY),
                column("index", Kind.COUNT, nullable=False),
                column("playerIn", Kind.ID, nullable=True, id_form=_INT),
                column("playerOut", Kind.ID, nullable=True, id_form=_INT),
                column("minute", Kind.COUNT, nullable=True),
                column("assists", Kind.COUNT, nullable=True),
            ]
        ),
        key=("game_id", "team_id", "index"),
    )
)
"""One row per item of a team's ``formation.substitutions``, in list order (none where the file gives the text
``null`` for the list). ``playerIn`` is null where the file gives 0; ``assists`` is null where the item has
no such field."""
