"""The StatsBomb provider tables (ADR-142): each held field of the events, match, lineups and 360 files that no common
table holds has one typed home here."""

from __future__ import annotations

import pyarrow as pa

from silly_kicks.ingest._instants import DATE_TIME_PRECISIONS
from silly_kicks.ingest._provider_paths import event_key_columns, path_column
from silly_kicks.ingest.schema import (
    PERIOD_IDS,
    PERSON_KINDS,
    IdForm,
    Kind,
    TableSchema,
    column,
    register_provider_table,
)
from silly_kicks.ingest.statsbomb._event_paths import EVENT_PATHS, SHOT_FREEZE_FRAME_PATHS, TACTICS_LINEUP_PATHS

__all__ = [
    "END_LOCATION_PATHS",
    "EVENTS_HELD_PATHS",
    "EVENTS_STATSBOMB",
    "EVENT_TYPES",
    "FREEZE_FRAMES_STATSBOMB",
    "MATCH_INFORMATION_STATSBOMB",
    "PERSONS_STATSBOMB",
    "PLAYERS_STATSBOMB",
    "PLAYER_CARDS_STATSBOMB",
    "PLAYER_POSITIONS_STATSBOMB",
    "PROVIDER_EVENT_PATHS",
    "SHOT_FREEZE_FRAME_PLAYERS_STATSBOMB",
    "TACTICS_LINEUP_PLAYERS_STATSBOMB",
    "TEAMS_STATSBOMB",
    "TEAM_FORMATIONS_STATSBOMB",
    "TEAM_LINEUP_EVENTS_STATSBOMB",
    "THREE_SIXTY_FRAMES_STATSBOMB",
    "VISIBLE_AREAS_STATSBOMB",
    "VISIBLE_AREA_STATES",
    "Z_PATHS",
]

_BY = IdForm.BY_PROVIDER
_INT = IdForm.INTEGER

END_LOCATION_PATHS: tuple[str, ...] = (
    "pass.end_location",
    "carry.end_location",
    "shot.end_location",
    "goalkeeper.end_location",
)
"""The end locations of an event: a record holds at most one (held: 0 of 15,073,454 hold two); ``events`` holds it."""

EVENTS_HELD_PATHS: frozenset[str] = frozenset(
    {"id", "period", "timestamp", "team.id", "player.id", "type.name", "location", "match_id", *END_LOCATION_PATHS}
)
"""The event paths that ``events`` holds (``match_id``: the open form's copy of ``game_id``, checked against it)."""

EVENT_TYPES: frozenset[str] = frozenset(
    {
        "50/50",
        "Bad Behaviour",
        "Ball Receipt*",
        "Ball Recovery",
        "Block",
        "Camera On",
        "Camera off",
        "Carry",
        "Clearance",
        "Dispossessed",
        "Dribble",
        "Dribbled Past",
        "Duel",
        "Error",
        "Foul Committed",
        "Foul Won",
        "Goal Keeper",
        "Half End",
        "Half Start",
        "Injury Stoppage",
        "Interception",
        "Miscontrol",
        "Offside",
        "Own Goal Against",
        "Own Goal For",
        "Pass",
        "Player Off",
        "Player On",
        "Pressure",
        "Referee Ball-Drop",
        "Shield",
        "Shot",
        "Starting XI",
        "Substitution",
        "Tactical Shift",
    }
)
"""The declared StatsBomb event types (``type.name``), as given: the 35 of the held files (33 pining, 35 open).
Another type, or none, is new content: the record has no row, and ``left_out`` holds it (``type_outside_domain``)."""

Z_PATHS: tuple[str, ...] = ("location", "shot.end_location")
"""The locations that can hold a third value (the height, as given): its column is ``<path>.z``."""

PROVIDER_EVENT_PATHS: tuple[tuple[str, Kind, IdForm | None, bool], ...] = tuple(
    entry for entry in EVENT_PATHS if entry[0] not in EVENTS_HELD_PATHS
)
"""The event paths that ``events_statsbomb`` holds: each path of :data:`EVENT_PATHS` that ``events`` does not."""


def _game() -> pa.Field:
    return column("game_id", Kind.ID, nullable=False, id_form=_BY)


EVENTS_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="events_statsbomb",
        schema=pa.schema(
            [
                *event_key_columns(),
                *(path_column(*entry) for entry in PROVIDER_EVENT_PATHS),
                *(column(f"{path}.z", Kind.REAL, nullable=True) for path in Z_PATHS),
            ]
        ),
        key=("game_id", "event_id", "copy_index"),
    )
)
"""One row per StatsBomb event record in ``events``: each path of the record that ``events`` does not hold, typed by
its kind (``_event_paths``), and the third value of a 3-value location (``location.z``, ``shot.end_location.z``)."""

SHOT_FREEZE_FRAME_PLAYERS_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="shot_freeze_frame_players_statsbomb",
        schema=pa.schema(
            [
                *event_key_columns(),
                column("index", Kind.COUNT, nullable=False),
                column("x", Kind.REAL, nullable=True),
                column("y", Kind.REAL, nullable=True),
                *(path_column(*entry) for entry in SHOT_FREEZE_FRAME_PATHS if entry[0] != "location"),
            ]
        ),
        key=("game_id", "event_id", "copy_index", "index"),
    )
)
"""One row per object of a shot's ``shot.freeze_frame``, in list order (``index`` 0, 1, ...): the player's position
in the frame and orientation of ``events`` (reflected as its event), and each other field of the object."""

TACTICS_LINEUP_PLAYERS_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="tactics_lineup_players_statsbomb",
        schema=pa.schema(
            [
                *event_key_columns(),
                column("index", Kind.COUNT, nullable=False),
                *(path_column(*entry) for entry in TACTICS_LINEUP_PATHS),
            ]
        ),
        key=("game_id", "event_id", "copy_index", "index"),
    )
)
"""One row per object of an event's ``tactics.lineup`` (Starting XI, Tactical Shift), in list order."""

VISIBLE_AREA_STATES: frozenset[str] = frozenset({"published", "empty", "absent", "malformed"})
"""The states of a StatsBomb 360 frame's ``visible_area``: ``published`` (a list of number pairs; its points are rows of
``visible_areas_statsbomb``, of any count, also fewer than 3), ``empty`` (``[]``), ``absent`` (null, or no such key) and
``malformed`` (an odd count of values, a value that is not a number, or not a list: no point rows, and the frame
record goes to ``left_out`` with ``value_not_of_kind``). The released path keeps each published area, also a short or
malformed one, apart from no area (ADR-054/055)."""

THREE_SIXTY_FRAMES_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="three_sixty_frames_statsbomb",
        schema=pa.schema(
            [
                *event_key_columns(),
                column("visible_area_state", Kind.CODE, nullable=False, domain=sorted(VISIBLE_AREA_STATES)),
                column("direction_team_id", Kind.ID, id_form=_INT, nullable=True),
            ]
        ),
        key=("game_id", "event_id", "copy_index"),
    )
)
"""One row per StatsBomb 360 frame record that names an event with a row: the key of the frame's event (its first
copy), the state of its ``visible_area``, and the team whose attack gives the direction of the record as published
(null where it is not known, ADR-146). A frame with an empty ``freeze_frame`` keeps its row, so a published
frame stays apart from no frame. A frame of an event with no row, or a second frame of one event, goes to
``left_out``."""

FREEZE_FRAMES_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="freeze_frames_statsbomb",
        schema=pa.schema(
            [
                *event_key_columns(),
                column("index", Kind.COUNT, nullable=False),
                column("x", Kind.REAL, nullable=True),
                column("y", Kind.REAL, nullable=True),
                column("teammate", Kind.FLAG, nullable=True),
                column("actor", Kind.FLAG, nullable=True),
                column("keeper", Kind.FLAG, nullable=True),
            ]
        ),
        key=("game_id", "event_id", "copy_index", "index"),
    )
)
"""One row per player of a StatsBomb 360 frame, in list order: the position in the frame and orientation of
``events`` (reflected as its event) and the three flags as given; ``x`` and ``y`` are null for a null ``location`` and
for an event with no team. The key names the first ``events`` row of the frame's ``event_uuid``."""

VISIBLE_AREAS_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="visible_areas_statsbomb",
        schema=pa.schema(
            [
                *event_key_columns(),
                column("index", Kind.COUNT, nullable=False),
                column("x", Kind.REAL, nullable=True),
                column("y", Kind.REAL, nullable=True),
            ]
        ),
        key=("game_id", "event_id", "copy_index", "index"),
    )
)
"""One row per vertex of a StatsBomb 360 frame's ``visible_area``, in list order: the source's flat ``[x1, y1, x2,
y2, ...]`` list paired, in the frame and orientation of ``events`` (reflected as its event). No vertex is clipped: the
camera sees past the touchline (ADR-054). The points of an event with no team have null ``x`` and ``y``: no frame
of a team places them."""

MATCH_INFORMATION_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="match_information_statsbomb",
        schema=pa.schema(
            [
                _game(),
                column("competition_id", Kind.ID, nullable=True, id_form=_INT),
                column("competition_name", Kind.TEXT, nullable=True),
                column("competition_country_name", Kind.TEXT, nullable=True),
                column("competition_stage_id", Kind.ID, nullable=True, id_form=_INT),
                column("competition_stage_name", Kind.TEXT, nullable=True),
                column("season_id", Kind.ID, nullable=True, id_form=_INT),
                column("season_name", Kind.TEXT, nullable=True),
                column("stadium_id", Kind.ID, nullable=True, id_form=_INT),
                column("stadium_name", Kind.TEXT, nullable=True),
                column("stadium_country_id", Kind.ID, nullable=True, id_form=_INT),
                column("stadium_country_name", Kind.TEXT, nullable=True),
                column("home_score", Kind.COUNT, nullable=True),
                column("away_score", Kind.COUNT, nullable=True),
                column("attendance", Kind.COUNT, nullable=True),
                column("behind_closed_doors", Kind.FLAG, nullable=True),
                column("neutral_ground", Kind.FLAG, nullable=True),
                column("kick_off", Kind.TIME, nullable=True),
                column("match_week", Kind.COUNT, nullable=True),
                column("match_status", Kind.CODE, nullable=True),
                column("match_status_360", Kind.CODE, nullable=True),
                column("collection_status", Kind.CODE, nullable=True),
                column("play_status", Kind.CODE, nullable=True),
                column("last_updated", Kind.DATE_TIME_NO_ZONE, nullable=True),
                column("last_updated_precision", Kind.CODE, nullable=True, domain=DATE_TIME_PRECISIONS),
                column("last_updated_360", Kind.DATE_TIME_NO_ZONE, nullable=True),
                column("last_updated_360_precision", Kind.CODE, nullable=True, domain=DATE_TIME_PRECISIONS),
                column("data_version", Kind.TEXT, nullable=True),
                column("xy_fidelity_version", Kind.COUNT, nullable=True),
                column("shot_fidelity_version", Kind.COUNT, nullable=True),
            ]
        ),
        key=("game_id",),
    )
)
"""One row per match: each field of the match object that no common table holds. ``kick_off`` is the local time of day
(zone not stated) as a time from local midnight; ``last_updated`` and ``last_updated_360`` are dates and times with
no zone (the no-zone kind: no held value states a zone), and a value written to the minute reads with seconds 0.
``last_updated_precision`` and ``last_updated_360_precision`` state the precision to which each is written:
``minute``, ``second``, or ``fraction_1`` to ``fraction_6`` (the count of fraction digits), null where the field is
null; with the value they rebuild the text as written (the owner's decision of 2026-12-13).
``xy_fidelity_version`` and ``shot_fidelity_version`` are as given, null where the object has none; the ingestion map
does not read them (the coordinate map has no branch by version)."""

TEAMS_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="teams_statsbomb",
        schema=pa.schema(
            [
                _game(),
                column("team_id", Kind.ID, nullable=False, id_form=_BY),
                column("gender", Kind.CODE, nullable=True),
                column("group", Kind.TEXT, nullable=True),
                column("country_id", Kind.ID, nullable=True, id_form=_INT),
                column("country_name", Kind.TEXT, nullable=True),
            ]
        ),
        key=("game_id", "team_id"),
    )
)
"""One row per team of ``teams``: the match object's team fields that ``teams`` does not hold."""

PERSONS_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="persons_statsbomb",
        schema=pa.schema(
            [
                _game(),
                column("person_kind", Kind.CODE, nullable=False, domain=frozenset(PERSON_KINDS)),
                column("person_id", Kind.ID, nullable=False, id_form=_BY),
                column("name", Kind.TEXT, nullable=True),
                column("nickname", Kind.TEXT, nullable=True),
                column("birth_date", Kind.DATE, nullable=True),
                column("country_id", Kind.ID, nullable=True, id_form=_INT),
                column("country_name", Kind.TEXT, nullable=True),
            ]
        ),
        key=("game_id", "person_kind", "person_id"),
    )
)
"""One row per person of ``persons`` (the managers and the referee of the match object): the fields that
``persons`` does not hold."""

PLAYERS_STATSBOMB: TableSchema = register_provider_table(
    TableSchema(
        name="players_statsbomb",
        schema=pa.schema(
            [
                _game(),
                column("team_id", Kind.ID, nullable=False, id_form=_BY),
                column("player_id", Kind.ID, nullable=False, id_form=_BY),
                column("country_id", Kind.ID, nullable=True, id_form=_INT),
                column("country_name", Kind.TEXT, nullable=True),
                column("birth_date", Kind.DATE, nullable=True),
                column("gender", Kind.CODE, nullable=True),
                column("height", Kind.REAL, nullable=True),
                column("weight", Kind.REAL, nullable=True),
                column("goals", Kind.COUNT, nullable=True),
                column("assists", Kind.COUNT, nullable=True),
                column("own_goals", Kind.COUNT, nullable=True),
                column("penalties_scored", Kind.COUNT, nullable=True),
                column("penalties_missed", Kind.COUNT, nullable=True),
                column("penalties_saved", Kind.COUNT, nullable=True),
            ]
        ),
        key=("game_id", "team_id", "player_id"),
    )
)
"""One row per player of ``players``: the lineups fields that ``players`` does not hold (``stats.*`` as the
counts)."""


def _player_list(name: str, fields: list[pa.Field]) -> TableSchema:
    return register_provider_table(
        TableSchema(
            name=name,
            schema=pa.schema(
                [
                    _game(),
                    column("team_id", Kind.ID, nullable=False, id_form=_BY),
                    column("player_id", Kind.ID, nullable=False, id_form=_BY),
                    column("index", Kind.COUNT, nullable=False),
                    *fields,
                ]
            ),
            key=("game_id", "team_id", "player_id", "index"),
        )
    )


def _team_list(name: str, fields: list[pa.Field]) -> TableSchema:
    return register_provider_table(
        TableSchema(
            name=name,
            schema=pa.schema(
                [
                    _game(),
                    column("team_id", Kind.ID, nullable=False, id_form=_BY),
                    column("index", Kind.COUNT, nullable=False),
                    *fields,
                ]
            ),
            key=("game_id", "team_id", "index"),
        )
    )


def _period(name: str) -> pa.Field:
    return column(name, Kind.PERIOD, nullable=True, domain=PERIOD_IDS)


PLAYER_POSITIONS_STATSBOMB: TableSchema = _player_list(
    "player_positions_statsbomb",
    [
        column("position_id", Kind.ID, nullable=True, id_form=_INT),
        column("position", Kind.TEXT, nullable=True),
        column("from", Kind.TIME, nullable=True),
        column("to", Kind.TIME, nullable=True),
        _period("from_period"),
        _period("to_period"),
        column("start_reason", Kind.CODE, nullable=True),
        column("end_reason", Kind.CODE, nullable=True),
        column("counterpart_id", Kind.ID, nullable=True, id_form=_INT),
        column("counterpart_name", Kind.TEXT, nullable=True),
    ],
)
"""One row per object of a lineups player's ``positions``, in list order. ``from`` and ``to`` are the match clock
(``MM:SS``, ``MMM:SS`` or ``HH:MM:SS.fff`` in the file; each is the time since the match start) as a time."""

PLAYER_CARDS_STATSBOMB: TableSchema = _player_list(
    "player_cards_statsbomb",
    [
        column("time", Kind.TIME, nullable=True),
        column("card_type", Kind.CODE, nullable=True),
        column("reason", Kind.CODE, nullable=True),
        _period("period"),
    ],
)
"""One row per object of a lineups player's ``cards``, in list order. ``time`` is the match clock (``MM:SS`` in the
file) as a time."""

TEAM_FORMATIONS_STATSBOMB: TableSchema = _team_list(
    "team_formations_statsbomb",
    [
        _period("period"),
        column("timestamp", Kind.TIME, nullable=True),
        column("reason", Kind.CODE, nullable=True),
        column("formation", Kind.CODE, nullable=True),
    ],
)
"""One row per object of a lineups team's ``formations``, in list order. ``timestamp`` is the period clock
(``HH:MM:SS.fff``) as µs; ``formation`` is in its integer text form (``"4231"``), as ``tactics.formation``."""

TEAM_LINEUP_EVENTS_STATSBOMB: TableSchema = _team_list(
    "team_lineup_events_statsbomb",
    [
        _period("period"),
        column("timestamp", Kind.TIME, nullable=True),
        column("type", Kind.CODE, nullable=True),
        column("outcome", Kind.TEXT, nullable=True),
        column("player_id", Kind.ID, nullable=True, id_form=_BY),
        column("player_name", Kind.TEXT, nullable=True),
    ],
)
"""One row per object of a lineups team's ``events``, in list order. ``timestamp`` is the period clock as µs."""
