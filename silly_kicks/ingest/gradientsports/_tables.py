"""The Gradient Sports provider tables (ADR-142): each held field that no common table holds has one typed home here."""

from __future__ import annotations

import pyarrow as pa

from silly_kicks.ingest._provider_paths import EventPath, event_key_columns, path_column
from silly_kicks.ingest.gradientsports._event_paths import EVENT_PATHS, EVENT_PLAYER_PATHS
from silly_kicks.ingest.schema import PERIOD_IDS, IdForm, Kind, TableSchema, column, register_provider_table

__all__ = [
    "ATTACKING_DIRECTION_CODES",
    "ATTACKING_DIRECTION_PATH",
    "CONFIDENCE",
    "EVENTS_GRADIENTSPORTS",
    "EVENTS_HELD_PATHS",
    "EVENT_PLAYERS_GRADIENTSPORTS",
    "EVENT_TYPES",
    "FRAMES_GRADIENTSPORTS",
    "GAME_EVENT_TYPES",
    "MATCH_INFORMATION_GRADIENTSPORTS",
    "PLAYER_LIST_SIDES",
    "POSSESSION_EVENT_TYPES",
    "PROVIDER_EVENT_PATHS",
    "TRACKING_GAME_EVENTS_GRADIENTSPORTS",
    "TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS",
    "TRACKING_SMOOTHED_GRADIENTSPORTS",
    "TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS",
]

CONFIDENCE: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH"})
"""The GS ``confidence`` codes; ``tracking.confidence`` holds them in lower case."""

_INT = IdForm.INTEGER
_BY = IdForm.BY_PROVIDER


def _frame_key() -> list[pa.Field]:
    return [
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("period_id", Kind.PERIOD, nullable=False, domain=PERIOD_IDS),
        column("frame_id", Kind.FRAME, nullable=False),
        column("copy_index", Kind.COUNT, nullable=False),
    ]


FRAMES_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="frames_gradientsports",
        schema=pa.schema(
            [
                *_frame_key(),
                column("video_time", Kind.TIME, nullable=True),
                column("period_game_clock_time", Kind.TIME, nullable=True),
                column("game_event_id", Kind.ID, nullable=True, id_form=_INT),
                column("possession_event_id", Kind.ID, nullable=True, id_form=_INT),
            ]
        ),
        key=("game_id", "period_id", "frame_id", "copy_index"),
    )
)
"""One row per GS frame record: the frame fields that ``tracking`` does not hold. Its grain is no common table's grain
(``tracking`` has one row per object), so its name names its grain, ``frames``. ``copy_index`` 0 is the record in
``tracking``; 1, 2, ... a repeated record, in ``tracking_repeats`` (``videoTimeMs`` → ``video_time``,
``periodGameClockTime`` → ``period_game_clock_time``; the two event ids link the ``tracking_*_events`` rows)."""

TRACKING_SMOOTHED_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="tracking_smoothed_gradientsports",
        schema=pa.schema(
            [
                *_frame_key(),
                column("player_id", Kind.ID, nullable=False, id_form=_BY, sentinel="ball"),
                column("smoothed_index", Kind.COUNT, nullable=False),
                column("x", Kind.REAL, nullable=True),
                column("y", Kind.REAL, nullable=True),
                column("z", Kind.REAL, nullable=True),
                column("is_detected", Kind.FLAG, nullable=True),
                column("confidence", Kind.CODE, nullable=True, domain=("low", "medium", "high")),
            ]
        ),
        key=("game_id", "period_id", "frame_id", "copy_index", "player_id", "smoothed_index"),
    )
)
"""One row per object of a GS record's smoothed lists (``homePlayersSmoothed``, ``awayPlayersSmoothed``,
``ballsSmoothed``), in the frame and orientation of ``tracking``. A smoothed list can hold one jersey more than once in
one record, with other positions: ``smoothed_index`` is its place among that jersey's copies in the record, in file
order (0, 1, ...)."""

TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="tracking_smoothed_unidentified_gradientsports",
        schema=pa.schema(
            [
                *_frame_key(),
                column("team_id", Kind.ID, nullable=False, id_form=_BY),
                column("label_in_frame", Kind.COUNT, nullable=False),
                column("smoothed_index", Kind.COUNT, nullable=False),
                column("x", Kind.REAL, nullable=True),
                column("y", Kind.REAL, nullable=True),
                column("z", Kind.REAL, nullable=True),
                column("is_detected", Kind.FLAG, nullable=True),
                column("confidence", Kind.CODE, nullable=True, domain=("low", "medium", "high")),
            ]
        ),
        key=("game_id", "period_id", "frame_id", "copy_index", "team_id", "label_in_frame", "smoothed_index"),
    )
)
"""The smoothed player rows of a period whose team lists GS gives swapped (``periods.team_lists_swapped``), as
:data:`TRACKING_SMOOTHED_GRADIENTSPORTS` with no certain player: each row under its right team, with the shirt label as
given (``label_in_frame``, as ``tracking_unidentified``). The period's smoothed ball rows stay in
:data:`TRACKING_SMOOTHED_GRADIENTSPORTS`."""

TRACKING_GAME_EVENTS_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="tracking_game_events_gradientsports",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=_BY),
                column("game_event_id", Kind.ID, nullable=False, id_form=_INT),
                column("game_event_type", Kind.CODE, nullable=True),
                column("formatted_game_clock", Kind.TEXT, nullable=True),
                column("player_id", Kind.ID, nullable=True, id_form=_INT),
                column("player_name", Kind.TEXT, nullable=True),
                column("shirt_number", Kind.COUNT, nullable=True),
                column("position_group_type", Kind.CODE, nullable=True),
                column("team_id", Kind.ID, nullable=True, id_form=_INT),
                column("team_name", Kind.TEXT, nullable=True),
                column("start_time", Kind.TIME, nullable=True),
                column("end_time", Kind.TIME, nullable=True),
                column("duration", Kind.TIME, nullable=True),
                column("inserted_at", Kind.DATE_TIME_NO_ZONE, nullable=True),
                column("updated_at", Kind.DATE_TIME_NO_ZONE, nullable=True),
                column("video_url", Kind.TEXT, nullable=True),
                column(
                    "is_home_team", Kind.FLAG, nullable=True
                ),  # `home_team` (1 / 0): `metadata.home_team` is the name
                column("sequence", Kind.COUNT, nullable=True),
                column("home_ball", Kind.FLAG, nullable=True),
                column("start_frame", Kind.FRAME, nullable=True),
                column("end_frame", Kind.FRAME, nullable=True),
            ]
        ),
        key=("game_id", "game_event_id"),
    )
)
"""One row per ``game_event_id`` of the GS tracking file: the ``game_event`` record that its frames carry (each frame's
copy equals the first). It is another revision of the game events than the GS events file (spec §3.3): not the events
of ``events_gradientsports``."""

TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="tracking_possession_events_gradientsports",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=_BY),
                column("possession_event_id", Kind.ID, nullable=False, id_form=_INT),
                column("game_event_id", Kind.ID, nullable=True, id_form=_INT),
                column("possession_event_type", Kind.CODE, nullable=True),
                column("formatted_game_clock", Kind.TEXT, nullable=True),
                column("start_time", Kind.TIME, nullable=True),
                column("inserted_at", Kind.DATE_TIME_NO_ZONE, nullable=True),
                column("updated_at", Kind.DATE_TIME_NO_ZONE, nullable=True),
                column("start_frame", Kind.FRAME, nullable=True),
            ]
        ),
        key=("game_id", "possession_event_id"),
    )
)
"""One row per ``possession_event_id`` of the GS tracking file: the ``possession_event`` record that its frames carry
(each frame's copy equals the first); another revision than the GS events file, as
:data:`TRACKING_GAME_EVENTS_GRADIENTSPORTS`."""


def _kit(ground: str) -> list[pa.Field]:
    return [
        column(f"{ground}_{name}", Kind.TEXT, nullable=True)
        for name in (
            "short_name",
            "kit_name",
            "kit_primary_color",
            "kit_primary_text_color",
            "kit_secondary_color",
            "kit_secondary_text_color",
        )
    ]


MATCH_INFORMATION_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="match_information_gradientsports",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=_BY),
                column("competition_id", Kind.ID, nullable=True, id_form=_INT),
                column("competition_name", Kind.TEXT, nullable=True),
                column("season", Kind.TEXT, nullable=True),
                column("week", Kind.COUNT, nullable=True),
                column("date_time", Kind.INSTANT, nullable=True),
                column("stadium_id", Kind.ID, nullable=True, id_form=_INT),
                column("stadium_name", Kind.TEXT, nullable=True),
                column("pitch_id", Kind.ID, nullable=True, id_form=_INT),
                column("pitch_start_date", Kind.DATE, nullable=True),
                column("pitch_end_date", Kind.DATE, nullable=True),
                column("video_url", Kind.TEXT, nullable=True),
                column("start_period1", Kind.TIME, nullable=True),
                column("end_period1", Kind.TIME, nullable=True),
                column("start_period2", Kind.TIME, nullable=True),
                column("end_period2", Kind.TIME, nullable=True),
                column("period1", Kind.TIME, nullable=True),
                column("period2", Kind.TIME, nullable=True),
                column("half_period", Kind.TIME, nullable=True),
                column("home_team_start_left", Kind.FLAG, nullable=True),
                column("home_team_start_left_extra_time", Kind.FLAG, nullable=True),
                *_kit("home"),
                *_kit("away"),
                column("generated_time", Kind.INSTANT, nullable=True),
                column("smoothed_time", Kind.INSTANT, nullable=True),
                column("version", Kind.TEXT, nullable=True),
            ]
        ),
        key=("game_id",),
    )
)
"""One row per GS match: each metadata fact that no common table holds, and the four delivery facts of the tracking
file (``generatedTime``, ``smoothedTime``, ``version``: on its first record; ``gameRefId`` is the match id, whose
home is ``metadata.game_id``). ``period1`` and
``period2`` are given in minutes; ``start_period*``, ``end_period*`` and ``half_period`` in seconds of video time."""


# ---------------------------------------------------------------------------------------------------------- events

GAME_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "END",
        "FIRSTKICKOFF",
        "FOUL",
        "FOURTHKICKOFF",
        "G",
        "OFF",
        "ON",
        "OTB",
        "OUT",
        "SECONDKICKOFF",
        "SUB",
        "THIRDKICKOFF",
    }
)
"""The GS ``gameEvents.gameEventType`` codes, each held (``m_gs_events.json`` ``d328ca8c52dbce78``, 64 matches)."""

POSSESSION_EVENT_TYPES: frozenset[str] = frozenset({"BC", "CH", "CL", "CR", "FO", "IT", "PA", "RE", "SH", "TC"})
"""The GS ``possessionEvents.possessionEventType`` codes, each held (``m_gs_events.json`` ``d328ca8c52dbce78``)."""

EVENT_TYPES: frozenset[str] = GAME_EVENT_TYPES | POSSESSION_EVENT_TYPES
"""The domain of ``events.type`` for GS: ``possessionEventType``, else ``gameEventType`` (spec §6.2)."""

EVENTS_HELD_PATHS: frozenset[str] = frozenset(
    {"gameId", "gameEventId", "possessionEventId", "gameEvents.teamId", "gameEvents.playerId"}
)
"""The event paths that ``events`` holds as given: ``gameId`` (``game_id``, checked against the metadata match id), the
two ids of ``event_id`` and the event's team and player. The period, the times, the two type codes and the ball stay in
``events_gradientsports`` as given, because ``events`` holds a value derived from them."""

PROVIDER_EVENT_PATHS: tuple[EventPath, ...] = tuple(entry for entry in EVENT_PATHS if entry[0] not in EVENTS_HELD_PATHS)
"""The event paths that ``events_gradientsports`` holds: each path of :data:`EVENT_PATHS` that ``events`` does not."""

PLAYER_LIST_SIDES: tuple[tuple[str, str], ...] = (("home", "homePlayers"), ("away", "awayPlayers"))
"""Each list of player objects of a GS event record: its ``side`` code and its field."""

ATTACKING_DIRECTION_PATH = "stadiumMetadata.teamAttackingDirection"
"""The GS statement of the acting team's attacking direction in the provider's frame: ``L`` or ``R``."""

ATTACKING_DIRECTION_CODES: frozenset[str] = frozenset({"L", "R"})
"""The domain of :data:`ATTACKING_DIRECTION_PATH` (C-389); its missing-value text ``nan`` reads as null."""

EVENTS_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="events_gradientsports",
        schema=pa.schema([*event_key_columns(), *(path_column(*entry) for entry in PROVIDER_EVENT_PATHS)]),
        key=("game_id", "event_id", "copy_index"),
    )
)
"""One row per GS event record in ``events``: each path of the record that ``events`` does not hold, typed by its kind
(``_event_paths``), as given. ``gameEvents.period`` is the provider's period (a shoot-out record keeps its period 4);
``ball[].x``, ``ball[].y`` and ``ball[].z`` are the ball as the provider wrote it, in the provider's frame (its
converted position is ``events.x``, ``events.y``). The provider's statements of the direction of its own frame
(``stadiumMetadata.homeTeamStartLeft``, ``stadiumMetadata.homeTeamStartLeftExtraTime``,
``stadiumMetadata.teamAttackingDirection``) are as given, in the provider's frame, before orientation (C-389); their
common form is ``periods.home_attacks_right``."""

EVENT_PLAYERS_GRADIENTSPORTS: TableSchema = register_provider_table(
    TableSchema(
        name="event_players_gradientsports",
        schema=pa.schema(
            [
                *event_key_columns(),
                column("side", Kind.CODE, nullable=False, domain=tuple(side for side, _ in PLAYER_LIST_SIDES)),
                column("index", Kind.COUNT, nullable=False),
                *(path_column(*entry) for entry in EVENT_PLAYER_PATHS),
            ]
        ),
        key=("game_id", "event_id", "copy_index", "side", "index"),
    )
)
"""One row per object of a GS event record's ``homePlayers`` or ``awayPlayers`` list, in list order (``index`` 0, 1,
...). ``side`` is the provider's list, as given. ``x`` and ``y`` are in the frame and orientation of ``events`` (the
period's direction); they are null where the period has no direction (a shoot-out record, whose items are frozen copies
of the ``END`` record's items). Each other field is as given."""
