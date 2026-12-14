"""The SkillCorner provider tables (ADR-142): each held field of the match and tracking files that no common table
holds has one typed home here."""

from __future__ import annotations

import pyarrow as pa

from silly_kicks.ingest._provider_paths import EventPath, event_key_columns, path_column
from silly_kicks.ingest.schema import PERIOD_IDS, IdForm, Kind, TableSchema, column, register_provider_table
from silly_kicks.ingest.skillcorner._event_paths import EVENT_PATHS

__all__ = [
    "EVENTS_HELD_PATHS",
    "EVENTS_SKILLCORNER",
    "EVENT_TYPES",
    "FRAMES_SKILLCORNER",
    "FRAME_RELATIVE_COLUMNS",
    "HOME_TEAM_SIDES",
    "MATCH_INFORMATION_SKILLCORNER",
    "PERIODS_SKILLCORNER",
    "PLAYERS_SKILLCORNER",
    "PLAYER_PERIODS_SKILLCORNER",
    "PLAYER_SEQUENCES_SKILLCORNER",
    "PROVIDER_EVENT_PATHS",
    "REFLECTED_XY_COLUMNS",
    "REFLECTED_X_COLUMNS",
]

HOME_TEAM_SIDES: tuple[str, ...] = ("left_to_right", "right_to_left")
"""The ``home_team_side`` codes: ``left_to_right`` is a period in which the home team attacks to positive x."""

_BY = IdForm.BY_PROVIDER
_INT = IdForm.INTEGER


def _game() -> pa.Field:
    return column("game_id", Kind.ID, nullable=False, id_form=_BY)


def _period() -> pa.Field:
    return column("period_id", Kind.PERIOD, nullable=False, domain=PERIOD_IDS)


def _player() -> pa.Field:
    return column("player_id", Kind.ID, nullable=False, id_form=_BY)


IMAGE_CORNERS: tuple[str, ...] = tuple(
    f"{axis}_{corner}" for corner in ("top_left", "bottom_left", "bottom_right", "top_right") for axis in ("x", "y")
)
"""The 8 ``image_corners_projection`` coordinates of a frame record."""

FRAMES_SKILLCORNER: TableSchema = register_provider_table(
    TableSchema(
        name="frames_skillcorner",
        schema=pa.schema(
            [
                _game(),
                _period(),
                column("frame_id", Kind.FRAME, nullable=False),
                column("copy_index", Kind.COUNT, nullable=False),
                *(column(f"image_corners_projection_{name}", Kind.REAL, nullable=True) for name in IMAGE_CORNERS),
            ]
        ),
        key=("game_id", "period_id", "frame_id", "copy_index"),
    )
)
"""One row per SkillCorner frame record, the key of ``frames_gradientsports``: the 8 coordinates of
``image_corners_projection`` (the camera view's corners on the pitch), in the frame and orientation of ``tracking``.
``copy_index`` 0 is the record in ``tracking``; 1, 2, ... a repeated ``(period, frame)`` record, in
``tracking_repeats``. ``possession.group`` and ``possession.player_id`` are ``tracking.ball_owning_team_id`` and
``ball_owning_player_id``."""

PERIODS_SKILLCORNER: TableSchema = register_provider_table(
    TableSchema(
        name="periods_skillcorner",
        schema=pa.schema(
            [
                _game(),
                _period(),
                column("home_team_side", Kind.CODE, nullable=True, domain=HOME_TEAM_SIDES),
                column("period_name", Kind.TEXT, nullable=True),
                column("start_frame_id", Kind.FRAME, nullable=True),
                column("end_frame_id", Kind.FRAME, nullable=True),
                column("duration_frames", Kind.COUNT, nullable=True),
                column("duration_minutes", Kind.REAL, nullable=True),
            ]
        ),
        key=("game_id", "period_id"),
    )
)
"""One row per period that the match file names, the companion of ``periods``: ``home_team_side`` (its item for the
period: item 0 is period 1) and the ``match_periods[]`` item of the period (``period`` → ``period_id``, ``name`` →
``period_name``, ``start_frame``, ``end_frame``, ``duration_frames``, ``duration_minutes``). ``periods`` holds the
direction that the side gives, after the keeper anchor (``direction_source``)."""

PLAYERS_SKILLCORNER: TableSchema = register_provider_table(
    TableSchema(
        name="players_skillcorner",
        schema=pa.schema(
            [
                _game(),
                _player(),
                column("team_player_id", Kind.ID, nullable=False, id_form=_INT),
                column("trackable_object", Kind.ID, nullable=True, id_form=_INT),
                column("birthday", Kind.DATE, nullable=True),
                column("gender", Kind.CODE, nullable=True),
                column("player_role_id", Kind.ID, nullable=True, id_form=_INT),
                column("player_role_name", Kind.TEXT, nullable=True),
                column("position_group", Kind.TEXT, nullable=True),
                column("goal", Kind.COUNT, nullable=True),
                column("own_goal", Kind.COUNT, nullable=True),
                column("yellow_card", Kind.COUNT, nullable=True),
                column("red_card", Kind.COUNT, nullable=True),
                column("injured", Kind.FLAG, nullable=True),
                column("start_time", Kind.TIME, nullable=True),
                column("end_time", Kind.TIME, nullable=True),
                column("last_modified", Kind.INSTANT, nullable=True),
                column("total_start_frame_id", Kind.FRAME, nullable=True),
                column("total_end_frame_id", Kind.FRAME, nullable=True),
                column("total_minutes_played", Kind.REAL, nullable=True),
                column("total_minutes_played_regular_time", Kind.REAL, nullable=True),
                column("total_minutes_tip", Kind.REAL, nullable=True),
                column("total_minutes_otip", Kind.REAL, nullable=True),
            ]
        ),
        key=("game_id", "player_id"),
    )
)
"""One row per player of the match file, the companion of ``players``: the ``players[]`` fields that ``players`` does
not hold (``player_role.id`` → ``player_role_id``, ``player_role.name`` → ``player_role_name``,
``player_role.position_group`` → ``position_group``; ``start_time``, ``end_time`` as clock spans; the
``playing_time.total`` object → ``total_*``, null where the player has no playing time)."""

PLAYER_PERIODS_SKILLCORNER: TableSchema = register_provider_table(
    TableSchema(
        name="player_periods_skillcorner",
        schema=pa.schema(
            [
                _game(),
                _player(),
                _period(),
                column("start_frame_id", Kind.FRAME, nullable=True),
                column("end_frame_id", Kind.FRAME, nullable=True),
                column("minutes_played", Kind.REAL, nullable=True),
                column("minutes_tip", Kind.REAL, nullable=True),
                column("minutes_otip", Kind.REAL, nullable=True),
            ]
        ),
        key=("game_id", "player_id", "period_id"),
    )
)
"""One row per item of a player's ``playing_time.by_period[]`` (``name`` ``period_2`` → ``period_id`` 2). The
``minutes_*`` are SkillCorner's own values; ``players.minutes_*`` stay null (ingestion fills no calculation)."""

PLAYER_SEQUENCES_SKILLCORNER: TableSchema = register_provider_table(
    TableSchema(
        name="player_sequences_skillcorner",
        schema=pa.schema(
            [
                _game(),
                _player(),
                column("sequence_index", Kind.COUNT, nullable=False),
                _period(),
                column("start_frame_id", Kind.FRAME, nullable=True),
                column("end_frame_id", Kind.FRAME, nullable=True),
            ]
        ),
        key=("game_id", "player_id", "sequence_index"),
    )
)
"""One row per item of a player's ``playing_time.sequences[]`` (form A only), in file order (``sequence_index`` 0,
1, ...; ``period`` ``period_2`` → ``period_id`` 2)."""


def _ground(ground: str) -> list[pa.Field]:
    return [
        column(f"{ground}_short_name", Kind.TEXT, nullable=True),
        column(f"{ground}_acronym", Kind.TEXT, nullable=True),
        column(f"{ground}_score", Kind.COUNT, nullable=True),
        column(f"{ground}_minutes_tip", Kind.REAL, nullable=True),
        column(f"{ground}_minutes_otip", Kind.REAL, nullable=True),
        column(f"{ground}_kit_id", Kind.ID, nullable=True, id_form=_INT),
        column(f"{ground}_kit_team_id", Kind.ID, nullable=True, id_form=_INT),
        column(f"{ground}_kit_name", Kind.TEXT, nullable=True),
        column(f"{ground}_kit_jersey_color", Kind.TEXT, nullable=True),
        column(f"{ground}_kit_number_color", Kind.TEXT, nullable=True),
        column(f"{ground}_kit_season_id", Kind.ID, nullable=True, id_form=_INT),
        column(f"{ground}_kit_season_name", Kind.TEXT, nullable=True),
        column(f"{ground}_kit_season_start_year", Kind.COUNT, nullable=True),
        column(f"{ground}_kit_season_end_year", Kind.COUNT, nullable=True),
    ]


MATCH_INFORMATION_SKILLCORNER: TableSchema = register_provider_table(
    TableSchema(
        name="match_information_skillcorner",
        schema=pa.schema(
            [
                _game(),
                column("status", Kind.CODE, nullable=True),
                column("date_time", Kind.INSTANT, nullable=True),
                column("competition_id", Kind.ID, nullable=True, id_form=_INT),
                column("competition_name", Kind.TEXT, nullable=True),
                column("competition_area", Kind.CODE, nullable=True),
                column("competition_gender", Kind.CODE, nullable=True),
                column("competition_age_group", Kind.CODE, nullable=True),
                column("competition_edition_id", Kind.ID, nullable=True, id_form=_INT),
                column("competition_edition_name", Kind.TEXT, nullable=True),
                column("season_id", Kind.ID, nullable=True, id_form=_INT),
                column("season_name", Kind.TEXT, nullable=True),
                column("season_start_year", Kind.COUNT, nullable=True),
                column("season_end_year", Kind.COUNT, nullable=True),
                column("round_id", Kind.ID, nullable=True, id_form=_INT),
                column("round_name", Kind.TEXT, nullable=True),
                column("round_number", Kind.COUNT, nullable=True),
                column("potential_overtime", Kind.FLAG, nullable=True),
                column("stadium_id", Kind.ID, nullable=True, id_form=_INT),
                column("stadium_name", Kind.TEXT, nullable=True),
                column("stadium_city", Kind.TEXT, nullable=True),
                column("stadium_capacity", Kind.COUNT, nullable=True),
                column("ball_trackable_object", Kind.ID, nullable=True, id_form=_INT),
                *_ground("home"),
                *_ground("away"),
            ]
        ),
        key=("game_id",),
    )
)
"""One row per match: the fields of the match file that no other table holds (``competition_edition.*``,
``competition_round.*``, ``stadium.*``, ``ball.trackable_object``; per team its ``short_name``, ``acronym``, score,
``playing_time`` minutes and kit). ``minutes_tip`` and ``minutes_otip`` are SkillCorner's minutes with the team in
and out of possession."""


# ---------------------------------------------------------------------------------------------------------- events

EVENT_TYPES: frozenset[str] = frozenset({"passing_option", "player_possession", "on_ball_engagement", "off_ball_run"})
"""The SkillCorner ``event_type`` codes, each held (spec §6.2): the domain of ``events.type``."""

EVENTS_HELD_PATHS: frozenset[str] = frozenset(
    {"event_id", "match_id", "period", "team_id", "player_id", "event_type", "frame_start"}
)
"""The event columns that ``events`` holds as given: ``event_id``, ``match_id`` (``game_id``, checked against the
match file), ``period``, ``team_id``, ``player_id``, ``event_type`` (``type``) and ``frame_start`` (``frame_id``). The
times and the start and end positions stay in ``events_skillcorner`` as given, because ``events`` holds a value
derived from them."""

PROVIDER_EVENT_PATHS: tuple[EventPath, ...] = tuple(entry for entry in EVENT_PATHS if entry[0] not in EVENTS_HELD_PATHS)
"""The event columns that ``events_skillcorner`` holds: each column of :data:`EVENT_PATHS` that ``events`` does not."""

REFLECTED_XY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("player_in_possession_x_start", "player_in_possession_y_start"),
    ("player_in_possession_x_end", "player_in_possession_y_end"),
    ("player_targeted_x_pass", "player_targeted_y_pass"),
    ("player_targeted_x_reception", "player_targeted_y_reception"),
)
"""The positions of ``events_skillcorner`` with no home in a common table: converted, as ``events.x``, ``y`` (C-384):
each row of the away team is reflected, (x, y) -> (-x, -y)."""

REFLECTED_X_COLUMNS: tuple[str, ...] = ("last_defensive_line_x_start", "last_defensive_line_x_end")
"""The x-only lines of ``events_skillcorner``: converted as the positions, x -> -x for each row of the away team."""

FRAME_RELATIVE_COLUMNS: tuple[str, ...] = (
    "pass_angle",
    "pass_angle_received",
    "trajectory_angle",
    "angle_of_engagement",
    "interplayer_angle",
    "player_targeted_angle_to_goal_start",
    "player_targeted_angle_to_goal_end",
    "pass_direction",
    "pass_direction_received",
    "trajectory_direction",
    "interplayer_direction",
)
"""The angles and direction codes of ``events_skillcorner``: no coordinate, so each is as given (C-388). Each angle,
measured against the positions of its own row over 909 matches (``sc_angle_probe`` ``f11c6292c01f4692``; a value within
5 degrees of the vector's angle):

- ``trajectory_angle``: a direction in the acting team's frame, the angle of (``x_start``, ``y_start``) to
  (``x_end``, ``y_end``) (97.18 percent of 3,780,700 rows).
- ``interplayer_angle``: as given; the frame is not determined (best match 73.1 percent of 2,307,846 rows, the angle
  of the carrier's start to the row's start).
- ``pass_angle``: as given; the frame is not determined (best match 33.1 percent of 648,985 rows).
- ``pass_angle_received``: as given; the frame is not determined (best match 3.9 percent of 645,883 rows).
- ``angle_of_engagement``: as given; the frame is not determined (best match 6.5 percent of 791,233 rows).
- ``player_targeted_angle_to_goal_start``: as given; the frame is not determined (best match 15.1 percent of 792,254
  rows).
- ``player_targeted_angle_to_goal_end``: as given; the frame is not determined (best match 15.4 percent of 792,254
  rows).

The four direction codes (``pass_direction``, ``pass_direction_received``, ``trajectory_direction``,
``interplayer_direction``) are SkillCorner's own codes, as given."""

EVENTS_SKILLCORNER: TableSchema = register_provider_table(
    TableSchema(
        name="events_skillcorner",
        schema=pa.schema([*event_key_columns(), *(path_column(*entry) for entry in PROVIDER_EVENT_PATHS)]),
        key=("game_id", "event_id", "copy_index"),
    )
)
"""One row per SkillCorner event record in ``events``: each column of the record that ``events`` does not hold, typed by
its kind (``_event_paths``; a column of form A only is null in form C). ``x_start``, ``y_start``, ``x_end`` and
``y_end`` are as given, in the acting team's attacking frame (their converted values are ``events.x``, ``y``,
``end_x``, ``end_y``). The positions of :data:`REFLECTED_XY_COLUMNS` and :data:`REFLECTED_X_COLUMNS` are in the frame
of ``events``; the angles and codes of :data:`FRAME_RELATIVE_COLUMNS` are as given, against the acting team's own
attack."""
