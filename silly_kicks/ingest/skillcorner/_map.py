"""The SkillCorner map: one match's parsed match file, tracking records and event records in, typed tables out
(ADR-142).

The map is pure: it reads no file (:mod:`silly_kicks.ingest.skillcorner._read` does, for each of the three artifact
forms) and returns each table after the four checks of :func:`~silly_kicks.ingest.checks.check_tables`.

- Each held field has one home: a column of a common table (``metadata``, ``teams``, ``players``, ``persons``,
  ``periods``, ``tracking``, ``tracking_repeats``) or of a SkillCorner provider table (``frames_skillcorner``,
  ``periods_skillcorner``, ``players_skillcorner``, ``player_periods_skillcorner``, ``player_sequences_skillcorner``,
  ``match_information_skillcorner``). SkillCorner gives no officials' frames: ``officials_tracking`` has no rows.
- The dynamic event records: ``events`` and ``events_skillcorner``, by the rules of
  :mod:`silly_kicks.ingest.skillcorner._events` (no events file: no rows). Each is in its acting team's frame, so its
  position does not take a period's direction, and the keeper anchor below does not move it. A period with events and
  no tracking rows has a ``periods`` row from its events (no frame; it starts at 0, its zero; its end the latest event
  time of a first copy). Such a period with no direction is counted in ``unoriented_periods``, and its events keep
  their positions, which need no period direction (C-391).
- ``persons``: each team's coach (``home_team_coach``, ``away_team_coach``: ``person_kind`` ``coach``) and each
  ``referees[]`` item (``referee``). A person whom the file gives twice in one kind (one coach for both teams) keeps
  the row of the first item in file order; a person of another kind with the same id is a second row (the key holds
  ``person_kind``); the later item goes to ``left_out`` (reason ``key_held_twice``, source
  ``skillcorner_match_person``, its index in the order home coach, away coach, referees), as ``{field: object}``.
- ``tracking``: one ball row per frame record (``ball_data``; null position where the record holds none) and one row
  per ``player_data[]`` item. A player's team is its ``players[].team_id`` in the match file. ``possession.group``
  (``home team`` / ``away team``) is ``ball_owning_team_id`` and ``possession.player_id`` is ``ball_owning_player_id``,
  on each row of the frame. ``timestamp`` is the match clock less the nominal start of the period (0, 45, 90, 105, 120
  minutes; ``zero_source`` ``match_clock``).
- A repeated ``(period, frame)`` record: the first copy is in ``tracking``, each later copy in ``tracking_repeats``
  with its ``copy_index`` (1, 2, ...); its ``frames_skillcorner`` row carries the same ``copy_index``. The rows of
  ``tracking`` alone set each period's bounds.
- Orientation ``static_home_away``: ``home_team_side`` gives each period's direction (item 0 is period 1;
  ``left_to_right`` is a period in which the home team attacks to positive x). Each row of a period in which the home
  team plays right to left is reflected, (x, y) → (-x, -y), the ``image_corners_projection`` coordinates too. In a
  period with no side the keepers alone give its direction (``direction_source`` ``keeper_only``, the owner's
  decision of 2026-12-12), or, with nothing to check, its rows have null ``x`` and ``y``. Then the keeper anchor of
  ADR-035 checks each of periods 1 to 4 with a provider direction
  (:mod:`silly_kicks.ingest._anchor`; ``periods.direction_source``).
- New content (a field that the declared structure does not know): the record keeps its rows, and a ``left_out`` row
  (reason ``undeclared_field``) holds the whole record. A frame record with no ``period`` (``no_period``), no
  ``timestamp`` (``no_time``), a ``period`` outside the domain (``period_outside_domain``) or a
  ``possession.player_id`` with no integer form (``id_not_integer``) has no row; ``left_out`` holds it.
- A damaged file stops the match with :class:`SkillcornerFileError`: a value that does not read as its kind or
  domain, a record with no key value, a player of a team that is not in the match, a ``player_data`` or
  ``possession`` player who is no player of the match file, or one player twice in one frame record.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import pyarrow as pa

from silly_kicks.ingest._anchor import anchor_periods, count_unchecked, count_unoriented
from silly_kicks.ingest._anchor import oriented as _oriented
from silly_kicks.ingest._json_fields import FieldReader, undeclared
from silly_kicks.ingest._on_pitch import mark_tables, unmarked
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
    TableSchema,
)
from silly_kicks.ingest.skillcorner import _values as v
from silly_kicks.ingest.skillcorner._errors import SkillcornerFileError
from silly_kicks.ingest.skillcorner._events import EventRows, map_events
from silly_kicks.ingest.skillcorner._read import MATCH_SOURCE, TRACKING_SOURCE
from silly_kicks.ingest.skillcorner._spans import on_pitch_codes
from silly_kicks.ingest.skillcorner._tables import (
    EVENT_TYPES,
    EVENTS_SKILLCORNER,
    FRAMES_SKILLCORNER,
    HOME_TEAM_SIDES,
    IMAGE_CORNERS,
    MATCH_INFORMATION_SKILLCORNER,
    PERIODS_SKILLCORNER,
    PLAYER_PERIODS_SKILLCORNER,
    PLAYER_SEQUENCES_SKILLCORNER,
    PLAYERS_SKILLCORNER,
)
from silly_kicks.spadl.skillcorner import _PERIOD_START_SECONDS

__all__ = ["DECLARED_MATCH", "DECLARED_TRACKING", "PROVIDER", "map_match"]

PROVIDER = "skillcorner"
_BALL = "ball"

# The nominal start of each period on the SkillCorner match clock, single-sourced with the events converter.
_PERIOD_ZERO_US: Mapping[int, int] = {period: round(s * 1_000_000) for period, s in _PERIOD_START_SECONDS.items()}

_FIELDS = FieldReader(SkillcornerFileError)
_read = _FIELDS.read
_required = _FIELDS.required
_object = _FIELDS.object
_list = _FIELDS.list

_PERSON = dict.fromkeys(("id", "first_name", "last_name"))
_KIT = {
    **dict.fromkeys(("id", "team_id", "name", "jersey_color", "number_color")),
    "season": dict.fromkeys(("id", "name", "start_year", "end_year")),
}
_TEAM = dict.fromkeys(("id", "name", "short_name", "acronym"))
_PLAYING_TIME = dict.fromkeys(("minutes_tip", "minutes_otip"))
_TOTAL = dict.fromkeys(
    ("start_frame", "end_frame", "minutes_played", "minutes_played_regular_time", "minutes_tip", "minutes_otip")
)
_BY_PERIOD = dict.fromkeys(("name", "start_frame", "end_frame", "minutes_played", "minutes_tip", "minutes_otip"))
_SEQUENCE = dict.fromkeys(("period", "start_frame", "end_frame"))
_MATCH_PLAYER = {
    **dict.fromkeys(
        (
            "id",
            "first_name",
            "last_name",
            "short_name",
            "birthday",
            "gender",
            "number",
            "team_id",
            "team_player_id",
            "trackable_object",
            "start_time",
            "end_time",
            "goal",
            "own_goal",
            "yellow_card",
            "red_card",
            "injured",
            "last_modified",
        )
    ),
    "player_role": dict.fromkeys(("id", "name", "acronym", "position_group")),
    "playing_time": {"total": _TOTAL, "by_period": [_BY_PERIOD], "sequences": [_SEQUENCE]},
}
DECLARED_MATCH: Mapping[str, object] = {
    **dict.fromkeys(("id", "status", "date_time", "pitch_length", "pitch_width", "home_team_score", "away_team_score")),
    "home_team": _TEAM,
    "away_team": _TEAM,
    "home_team_kit": _KIT,
    "away_team_kit": _KIT,
    "home_team_coach": _PERSON,
    "away_team_coach": _PERSON,
    "home_team_playing_time": _PLAYING_TIME,
    "away_team_playing_time": _PLAYING_TIME,
    "competition_edition": {
        "id": None,
        "name": None,
        "competition": dict.fromkeys(("id", "area", "name", "gender", "age_group")),
        "season": dict.fromkeys(("id", "name", "start_year", "end_year")),
    },
    "competition_round": dict.fromkeys(("id", "name", "round_number", "potential_overtime")),
    "stadium": dict.fromkeys(("id", "name", "city", "capacity")),
    "ball": {"trackable_object": None},
    "home_team_side": [None],
    "match_periods": [
        dict.fromkeys(("period", "name", "start_frame", "end_frame", "duration_frames", "duration_minutes"))
    ],
    # No held file holds a referee (each `referees` list is empty); an item is read as a coach object is.
    "referees": [_PERSON],
    "players": [_MATCH_PLAYER],
}
"""The declared structure of the match file (forms A, B and C)."""

DECLARED_TRACKING: Mapping[str, object] = {
    "frame": None,
    "timestamp": None,
    "period": None,
    "ball_data": dict.fromkeys(("x", "y", "z", "is_detected")),
    "possession": dict.fromkeys(("player_id", "group")),
    "image_corners_projection": dict.fromkeys(IMAGE_CORNERS),
    "player_data": [dict.fromkeys(("player_id", "x", "y", "is_detected"))],
}
"""The declared structure of one frame record (forms A, B and C)."""

_GROUPS = ("home team", "away team")
# The person objects of the match file (the two coaches, then each referee), as a record kind of `left_out`.
PERSON_SOURCE = "skillcorner_match_person"


@dataclass(frozen=True)
class _Match:
    game_id: str
    home_team_id: str
    away_team_id: str
    sides: tuple[str | None, ...]
    team_of_player: Mapping[str, str]

    def home_attacks_right(self, period: int) -> bool | None:
        side = self.sides[period - 1] if 0 < period <= len(self.sides) else None
        return None if side is None else side == "left_to_right"


# ------------------------------------------------------------------------------------------------------ match file


def _match(meta: Mapping[str, object]) -> _Match:
    def team(key: str) -> str:
        return _required(
            integer_id_text, _object(meta.get(key), MATCH_SOURCE, "match", key).get("id"), MATCH_SOURCE, "match", key
        )

    home, away = team("home_team"), team("away_team")
    sides = tuple(
        _read(lambda x: v.code(x, frozenset(HOME_TEAM_SIDES)), side, MATCH_SOURCE, "match", "home_team_side[]")
        for side in _list(meta.get("home_team_side"), MATCH_SOURCE, "match", "home_team_side")
    )
    teams: dict[str, str] = {}
    for i, item in enumerate(_list(meta.get("players"), MATCH_SOURCE, "match", "players")):
        record = f"players[{i}]"
        player = _object(item, MATCH_SOURCE, "match", record)
        player_id = _required(integer_id_text, player.get("id"), MATCH_SOURCE, record, "id")
        team_id = _required(integer_id_text, player.get("team_id"), MATCH_SOURCE, record, "team_id")
        if team_id not in (home, away):
            raise SkillcornerFileError(MATCH_SOURCE, record, "team_id", f"{team_id!r} is not a team of the match")
        if player_id in teams:
            raise SkillcornerFileError(MATCH_SOURCE, record, "id", f"{player_id!r} is held twice")
        teams[player_id] = team_id
    return _Match(
        game_id=_required(integer_id_text, meta.get("id"), MATCH_SOURCE, "match", "id"),
        home_team_id=home,
        away_team_id=away,
        sides=sides,
        team_of_player=teams,
    )


def _get(meta: Mapping[str, object], path: str) -> object:
    """The value at a dotted path of the match object; a null object on the way gives a null."""
    value: object = meta
    for key in path.split("."):
        if value is None:
            return None
        value = _object(value, MATCH_SOURCE, "match", path).get(key)
    return value


def _metadata_table(meta: Mapping[str, object], match: _Match) -> pa.Table:
    def read(read: Callable[[object], object], path: str) -> object:
        return _read(read, _get(meta, path), MATCH_SOURCE, "match", path)

    row = {
        "provider": PROVIDER,
        "game_id": match.game_id,
        "game_date": read(v.day, "date_time"),
        "home_team": _required(v.text, _get(meta, "home_team.name"), MATCH_SOURCE, "match", "home_team.name"),
        "home_team_id": match.home_team_id,
        "away_team": _required(v.text, _get(meta, "away_team.name"), MATCH_SOURCE, "match", "away_team.name"),
        "away_team_id": match.away_team_id,
        "pitch_length": _required(v.real, meta.get("pitch_length"), MATCH_SOURCE, "match", "pitch_length"),
        "pitch_width": _required(v.real, meta.get("pitch_width"), MATCH_SOURCE, "match", "pitch_width"),
        "fps": None,  # the files do not state it
        "version": None,
        "coordinate_system": "cdf",
        "orientation": "static_home_away",
        "pitch_size_source": "provider",
        "z_source": "estimated",  # ADR-125: the broadcast ball height is estimated
        "speed_source": "absent",
        "schema_version": SCHEMA_VERSION,
        "source_file_id": None,
    }
    return pa.Table.from_pylist([row], schema=METADATA.schema)


def _teams_table(meta: Mapping[str, object], match: _Match) -> pa.Table:
    rows = [
        {"game_id": match.game_id, "team_id": team_id, "name": _get(meta, f"{key}.name"), "ground": ground}
        for key, team_id, ground in (
            ("home_team", match.home_team_id, "home"),
            ("away_team", match.away_team_id, "away"),
        )
    ]
    return pa.Table.from_pylist(rows, schema=TEAMS.schema)


def _persons_table(meta: Mapping[str, object], match: _Match, left_out: LeftOutRows) -> pa.Table:
    rows = []
    held: set[tuple[str, str]] = set()
    people: list[tuple[str, object, str, str | None]] = [
        (f"{ground}_team_coach", meta.get(f"{ground}_team_coach"), "coach", team_id)
        for ground, team_id in (("home", match.home_team_id), ("away", match.away_team_id))
    ]
    people += [
        (f"referees[{i}]", item, "referee", None)
        for i, item in enumerate(_list(meta.get("referees"), MATCH_SOURCE, "match", "referees"))
    ]
    for index, (record, value, kind, team_id) in enumerate(people):
        if value is None:
            continue
        person = _object(value, MATCH_SOURCE, "match", record)
        person_id = _required(integer_id_text, person.get("id"), MATCH_SOURCE, record, "id")
        if (kind, person_id) in held:  # the first item of a kind and id keeps the row; this one is set aside
            left_out.add(PERSON_SOURCE, "key_held_twice", index, {record: value})
            continue
        held.add((kind, person_id))
        rows.append(
            {
                "game_id": match.game_id,
                "person_id": person_id,
                "person_kind": kind,
                "team_id": team_id,
                "role": None,
                "first_name": _read(v.text, person.get("first_name"), MATCH_SOURCE, record, "first_name"),
                "last_name": _read(v.text, person.get("last_name"), MATCH_SOURCE, record, "last_name"),
                "short_name": None,
            }
        )
    return pa.Table.from_pylist(rows, schema=PERSONS.schema)


def _player_tables(meta: Mapping[str, object], match: _Match) -> dict[str, pa.Table]:
    players, companions, by_period, sequences = [], [], [], []
    for i, item in enumerate(_list(meta.get("players"), MATCH_SOURCE, "match", "players")):
        record = f"players[{i}]"
        player = _object(item, MATCH_SOURCE, "match", record)

        def read(read: Callable[[object], object], value: object, field: str, record: str = record) -> object:
            return _read(read, value, MATCH_SOURCE, record, field)

        player_id = _required(integer_id_text, player.get("id"), MATCH_SOURCE, record, "id")
        role = player.get("player_role")
        role = {} if role is None else _object(role, MATCH_SOURCE, record, "player_role")
        acronym = read(v.text, role.get("acronym"), "player_role.acronym")
        first = read(v.text, player.get("first_name"), "first_name")
        last = read(v.text, player.get("last_name"), "last_name")
        players.append(
            {
                "game_id": match.game_id,
                "team_id": match.team_of_player[player_id],
                "player_id": player_id,
                "name": " ".join(str(p) for p in (first, last) if p) or None,
                "nickname": read(v.text, player.get("short_name"), "short_name"),
                "first_name": first,
                "last_name": last,
                "jersey_number": read(v.count, player.get("number"), "number"),
                "position": acronym,
                "is_starter": None,  # the files do not state it
                "minutes_played": None,
                "minutes_ball_in_play": None,
                "minutes_in_possession": None,
                "minutes_out_possession": None,
                "is_goalkeeper": acronym == "GK",
                "is_goalkeeper_source": "native",
            }
        )
        playing = player.get("playing_time")
        playing = {} if playing is None else _object(playing, MATCH_SOURCE, record, "playing_time")
        total = playing.get("total")
        total = {} if total is None else _object(total, MATCH_SOURCE, record, "playing_time.total")
        companions.append(
            {
                "game_id": match.game_id,
                "player_id": player_id,
                "team_player_id": _required(
                    integer_id_text, player.get("team_player_id"), MATCH_SOURCE, record, "team_player_id"
                ),
                "trackable_object": read(integer_id_text, player.get("trackable_object"), "trackable_object"),
                "birthday": read(v.day, player.get("birthday"), "birthday"),
                "gender": read(v.code, player.get("gender"), "gender"),
                "player_role_id": read(integer_id_text, role.get("id"), "player_role.id"),
                "player_role_name": read(v.text, role.get("name"), "player_role.name"),
                "position_group": read(v.text, role.get("position_group"), "player_role.position_group"),
                **{
                    name: read(v.count, player.get(name), name)
                    for name in ("goal", "own_goal", "yellow_card", "red_card")
                },
                "injured": read(v.flag, player.get("injured"), "injured"),
                "start_time": read(v.clock_us, player.get("start_time"), "start_time"),
                "end_time": read(v.clock_us, player.get("end_time"), "end_time"),
                "last_modified": read(v.instant_us, player.get("last_modified"), "last_modified"),
                "total_start_frame_id": read(v.count, total.get("start_frame"), "playing_time.total.start_frame"),
                "total_end_frame_id": read(v.count, total.get("end_frame"), "playing_time.total.end_frame"),
                **{
                    f"total_{name}": read(v.real, total.get(name), f"playing_time.total.{name}")
                    for name in ("minutes_played", "minutes_played_regular_time", "minutes_tip", "minutes_otip")
                },
            }
        )
        for item_period in _list(playing.get("by_period"), MATCH_SOURCE, record, "playing_time.by_period"):
            period = _object(item_period, MATCH_SOURCE, record, "playing_time.by_period[]")
            field = "playing_time.by_period[]"
            by_period.append(
                {
                    "game_id": match.game_id,
                    "player_id": player_id,
                    "period_id": _required(v.period_name, period.get("name"), MATCH_SOURCE, record, f"{field}.name"),
                    "start_frame_id": read(v.count, period.get("start_frame"), f"{field}.start_frame"),
                    "end_frame_id": read(v.count, period.get("end_frame"), f"{field}.end_frame"),
                    **{
                        name: read(v.real, period.get(name), f"{field}.{name}")
                        for name in ("minutes_played", "minutes_tip", "minutes_otip")
                    },
                }
            )
        field = "playing_time.sequences[]"
        for n, item_sequence in enumerate(_list(playing.get("sequences"), MATCH_SOURCE, record, field)):
            sequence = _object(item_sequence, MATCH_SOURCE, record, field)
            sequences.append(
                {
                    "game_id": match.game_id,
                    "player_id": player_id,
                    "sequence_index": n,
                    "period_id": _required(
                        v.period_name, sequence.get("period"), MATCH_SOURCE, record, f"{field}.period"
                    ),
                    "start_frame_id": read(v.count, sequence.get("start_frame"), f"{field}.start_frame"),
                    "end_frame_id": read(v.count, sequence.get("end_frame"), f"{field}.end_frame"),
                }
            )
    return {
        "players": pa.Table.from_pylist(players, schema=PLAYERS.schema),
        "players_skillcorner": pa.Table.from_pylist(companions, schema=PLAYERS_SKILLCORNER.schema),
        "player_periods_skillcorner": pa.Table.from_pylist(by_period, schema=PLAYER_PERIODS_SKILLCORNER.schema),
        "player_sequences_skillcorner": pa.Table.from_pylist(sequences, schema=PLAYER_SEQUENCES_SKILLCORNER.schema),
    }


def _periods_skillcorner_table(meta: Mapping[str, object], match: _Match) -> pa.Table:
    rows: dict[int, dict[str, object]] = {}

    def row(period: int) -> dict[str, object]:
        empty = dict.fromkeys(PERIODS_SKILLCORNER.schema.names)
        return rows.setdefault(period, {**empty, "game_id": match.game_id, "period_id": period})

    for i, side in enumerate(match.sides):
        row(i + 1)["home_team_side"] = side
    for i, item in enumerate(_list(meta.get("match_periods"), MATCH_SOURCE, "match", "match_periods")):
        record = f"match_periods[{i}]"
        item_period = _object(item, MATCH_SOURCE, "match", record)
        period = _required(v.count, item_period.get("period"), MATCH_SOURCE, record, "period")
        if period in rows and rows[period]["period_name"] is not None:
            raise SkillcornerFileError(MATCH_SOURCE, record, "period", f"{period} is held twice")
        target = row(period)
        target["period_name"] = _read(v.text, item_period.get("name"), MATCH_SOURCE, record, "name")
        for column, name, read in (
            ("start_frame_id", "start_frame", v.count),
            ("end_frame_id", "end_frame", v.count),
            ("duration_frames", "duration_frames", v.count),
            ("duration_minutes", "duration_minutes", v.real),
        ):
            target[column] = _read(read, item_period.get(name), MATCH_SOURCE, record, name)
    return pa.Table.from_pylist([rows[p] for p in sorted(rows)], schema=PERIODS_SKILLCORNER.schema)


def _match_information_table(meta: Mapping[str, object], match: _Match) -> pa.Table:
    def read(read: Callable[[object], object], path: str) -> object:
        return _read(read, _get(meta, path), MATCH_SOURCE, "match", path)

    row: dict[str, object] = {
        "game_id": match.game_id,
        "status": read(v.code, "status"),
        "date_time": read(v.instant_us, "date_time"),
        "competition_id": read(integer_id_text, "competition_edition.competition.id"),
        "competition_name": read(v.text, "competition_edition.competition.name"),
        "competition_area": read(v.code, "competition_edition.competition.area"),
        "competition_gender": read(v.code, "competition_edition.competition.gender"),
        "competition_age_group": read(v.code, "competition_edition.competition.age_group"),
        "competition_edition_id": read(integer_id_text, "competition_edition.id"),
        "competition_edition_name": read(v.text, "competition_edition.name"),
        "season_id": read(integer_id_text, "competition_edition.season.id"),
        "season_name": read(v.text, "competition_edition.season.name"),
        "season_start_year": read(v.count, "competition_edition.season.start_year"),
        "season_end_year": read(v.count, "competition_edition.season.end_year"),
        "round_id": read(integer_id_text, "competition_round.id"),
        "round_name": read(v.text, "competition_round.name"),
        "round_number": read(v.count, "competition_round.round_number"),
        "potential_overtime": read(v.flag, "competition_round.potential_overtime"),
        "stadium_id": read(integer_id_text, "stadium.id"),
        "stadium_name": read(v.text, "stadium.name"),
        "stadium_city": read(v.text, "stadium.city"),
        "stadium_capacity": read(v.count, "stadium.capacity"),
        "ball_trackable_object": read(integer_id_text, "ball.trackable_object"),
    }
    for ground in ("home", "away"):
        team, kit = f"{ground}_team", f"{ground}_team_kit"
        row.update(
            {
                f"{ground}_short_name": read(v.text, f"{team}.short_name"),
                f"{ground}_acronym": read(v.text, f"{team}.acronym"),
                f"{ground}_score": read(v.count, f"{team}_score"),
                f"{ground}_minutes_tip": read(v.real, f"{team}_playing_time.minutes_tip"),
                f"{ground}_minutes_otip": read(v.real, f"{team}_playing_time.minutes_otip"),
                f"{ground}_kit_id": read(integer_id_text, f"{kit}.id"),
                f"{ground}_kit_team_id": read(integer_id_text, f"{kit}.team_id"),
                f"{ground}_kit_name": read(v.text, f"{kit}.name"),
                f"{ground}_kit_jersey_color": read(v.text, f"{kit}.jersey_color"),
                f"{ground}_kit_number_color": read(v.text, f"{kit}.number_color"),
                f"{ground}_kit_season_id": read(integer_id_text, f"{kit}.season.id"),
                f"{ground}_kit_season_name": read(v.text, f"{kit}.season.name"),
                f"{ground}_kit_season_start_year": read(v.count, f"{kit}.season.start_year"),
                f"{ground}_kit_season_end_year": read(v.count, f"{kit}.season.end_year"),
            }
        )
    return pa.Table.from_pylist([row], schema=MATCH_INFORMATION_SKILLCORNER.schema)


# --------------------------------------------------------------------------------------------------------- frames


@dataclass
class _Period:
    first_frame: int
    last_frame: int
    first_us: int
    last_us: int


class _Frames:
    """The rows of the tracking file, built record by record."""

    def __init__(self, match: _Match, left_out: LeftOutRows) -> None:
        self.match = match
        self.left_out = left_out
        self.tracking: list[tuple[object, ...]] = []
        self.repeats: list[tuple[object, ...]] = []
        self.frames: list[tuple[object, ...]] = []
        self.periods: dict[int, _Period] = {}
        self.copies: Counter[tuple[int, int]] = Counter()
        self.records = 0
        self.owner_of_group = {"home team": match.home_team_id, "away team": match.away_team_id}

    def add(self, index: int, record: Mapping[str, object]) -> None:
        self.records += 1
        where = f"record {index}"
        frame_id = _required(v.count, record.get("frame"), TRACKING_SOURCE, where, "frame")
        period = _read(v.count, record.get("period"), TRACKING_SOURCE, where, "period")
        possession = record.get("possession")
        possession = {} if possession is None else _object(possession, TRACKING_SOURCE, where, "possession")
        owner: str | None = None
        if period is None:
            reason: str | None = "no_period"
        elif period not in PERIOD_IDS:
            reason = "period_outside_domain"
        elif record.get("timestamp") is None:
            reason = "no_time"
        else:
            try:
                owner = integer_id_text(possession.get("player_id"))
                reason = None
            except IdNotIntegerError:
                reason = "id_not_integer"
        if reason is not None or period is None:  # one left_out row, with the reason that takes the row away
            self.left_out.add(TRACKING_SOURCE, reason or "no_period", index, record)
            return
        if undeclared(record, DECLARED_TRACKING):
            self.left_out.add(TRACKING_SOURCE, "undeclared_field", index, record)
        self._rows(record, where, period, frame_id, possession, owner)

    def _rows(
        self,
        record: Mapping[str, object],
        where: str,
        period: int,
        frame_id: int,
        possession: Mapping[str, object],
        owner: str | None,
    ) -> None:
        match = self.match
        clock = _required(v.clock_us, record.get("timestamp"), TRACKING_SOURCE, where, "timestamp")
        timestamp = clock - _PERIOD_ZERO_US[period]
        copy_index = self.copies[(period, frame_id)]
        self.copies[(period, frame_id)] += 1
        direction = match.home_attacks_right(period)
        if copy_index == 0:  # the rows of `tracking` alone set a period's bounds; a repeat never moves them
            span = self.periods.get(period)
            if span is None:
                self.periods[period] = _Period(frame_id, frame_id, timestamp, timestamp)
            else:
                span.first_frame = min(span.first_frame, frame_id)
                span.last_frame = max(span.last_frame, frame_id)
                span.first_us = min(span.first_us, timestamp)
                span.last_us = max(span.last_us, timestamp)
        target = self.tracking if copy_index == 0 else self.repeats
        tail = () if copy_index == 0 else (copy_index,)

        group = _read(
            lambda x: v.code(x, frozenset(_GROUPS)), possession.get("group"), TRACKING_SOURCE, where, "possession.group"
        )
        owning_team = None if group is None else self.owner_of_group[group]
        if owner is not None and owner not in match.team_of_player:
            raise SkillcornerFileError(
                TRACKING_SOURCE, where, "possession.player_id", f"{owner!r} is no player of the match file"
            )
        ball = record.get("ball_data")
        ball = {} if ball is None else _object(ball, TRACKING_SOURCE, where, "ball_data")
        x, y = _oriented(
            _read(v.real, ball.get("x"), TRACKING_SOURCE, where, "ball_data.x"),
            _read(v.real, ball.get("y"), TRACKING_SOURCE, where, "ball_data.y"),
            direction,
        )
        head = (match.game_id, frame_id, period, timestamp, None, owning_team)
        target.append(
            (
                *head,
                _BALL,
                _BALL,
                x,
                y,
                _read(v.real, ball.get("z"), TRACKING_SOURCE, where, "ball_data.z"),
                owner,
                _read(v.flag, ball.get("is_detected"), TRACKING_SOURCE, where, "ball_data.is_detected"),
                None,
                None,
                *tail,
            )
        )
        seen: set[str] = set()
        for item in _list(record.get("player_data"), TRACKING_SOURCE, where, "player_data"):
            player = _object(item, TRACKING_SOURCE, where, "player_data[]")
            player_id = _required(
                integer_id_text, player.get("player_id"), TRACKING_SOURCE, where, "player_data[].player_id"
            )
            team_id = match.team_of_player.get(player_id)
            if team_id is None:
                raise SkillcornerFileError(
                    TRACKING_SOURCE, where, "player_data[].player_id", f"{player_id!r} is no player of the match file"
                )
            if player_id in seen:  # one row per player and frame (the `tracking` key): a second is damage
                raise SkillcornerFileError(
                    TRACKING_SOURCE, where, "player_data[].player_id", f"{player_id!r} is held twice"
                )
            seen.add(player_id)
            x, y = _oriented(
                _read(v.real, player.get("x"), TRACKING_SOURCE, where, "player_data[].x"),
                _read(v.real, player.get("y"), TRACKING_SOURCE, where, "player_data[].y"),
                direction,
            )
            target.append(
                (
                    *head,
                    team_id,
                    player_id,
                    x,
                    y,
                    None,
                    owner,
                    _read(v.flag, player.get("is_detected"), TRACKING_SOURCE, where, "player_data[].is_detected"),
                    None,
                    None,
                    *tail,
                )
            )
        corners = record.get("image_corners_projection")
        corners = {} if corners is None else _object(corners, TRACKING_SOURCE, where, "image_corners_projection")
        values = {
            name: _read(v.real, corners.get(name), TRACKING_SOURCE, where, f"image_corners_projection.{name}")
            for name in IMAGE_CORNERS
        }
        for corner in ("top_left", "bottom_left", "bottom_right", "top_right"):
            values[f"x_{corner}"], values[f"y_{corner}"] = _oriented(
                values[f"x_{corner}"], values[f"y_{corner}"], direction
            )
        self.frames.append((match.game_id, period, frame_id, copy_index, *(values[name] for name in IMAGE_CORNERS)))


def _table(rows: list[tuple[object, ...]], declared: TableSchema, schema: pa.Schema | None = None) -> pa.Table:
    target = declared.schema if schema is None else schema
    if not rows:
        return target.empty_table()
    columns = list(zip(*rows, strict=True))
    return pa.Table.from_arrays([pa.array(c, type=f.type) for c, f in zip(columns, target, strict=True)], schema=target)


def _periods_table(match: _Match, periods: Mapping[int, _Period], events: EventRows) -> pa.Table:
    """A period's row comes from its ``tracking`` rows; a period with events and no tracking rows has a row from its
    events, with no frame (C-386): it starts at 0, its zero; its end is the latest event time of a first copy (C-391).
    """
    rows = [
        {
            "game_id": match.game_id,
            "period_id": period,
            "start_frame_id": span.first_frame,
            "end_frame_id": span.last_frame,
            "start_timestamp": span.first_us,
            "end_timestamp": span.last_us,
            "duration": span.last_us - span.first_us,
            "home_attacks_right": match.home_attacks_right(period),
            "direction_source": None,  # set by the keeper anchor
            "team_lists_swapped": False,  # a list swap cannot occur: the provider gives each player by its own id
            "zero_source": "match_clock",
        }
        for period, span in periods.items()
    ]
    rows += [
        {
            "game_id": match.game_id,
            "period_id": period,
            "start_frame_id": None,
            "end_frame_id": None,
            "start_timestamp": 0,  # the period's zero (match_clock), as the GS events-only row (C-391)
            "end_timestamp": end_us,
            "duration": end_us,
            "home_attacks_right": match.home_attacks_right(period),
            "direction_source": None,  # set by the keeper anchor: provider_unchecked, or none with no direction
            "team_lists_swapped": False,  # a list swap cannot occur: the provider gives each player by its own id
            "zero_source": "match_clock",
        }
        for period, end_us in events.period_end_us.items()
        if period not in periods
    ]
    return pa.Table.from_pylist(sorted(rows, key=lambda row: row["period_id"]), schema=PERIODS.schema)


# ------------------------------------------------------------------------------------------------------------- map


def map_match(
    meta: Mapping[str, object],
    records: Iterable[tuple[int, Mapping[str, object]]],
    events: tuple[bool, Iterable[tuple[int, Mapping[str, object]]]] | None = None,
) -> MatchTables:
    """Map one SkillCorner match: the match object, the frame records (with their index) and the event records (the
    form, ``True`` for CSV, and the records with their index; none: the event tables have no rows) in; each typed
    table, checked, and the report out.

    Raises:
        SkillcornerFileError: for a damaged file (the module rules).
        IngestCheckError: for a table that fails one of the four checks.
    """
    match = _match(meta)
    left_out = LeftOutRows(match.game_id)
    if undeclared(meta, DECLARED_MATCH):
        left_out.add(MATCH_SOURCE, "undeclared_field", 0, meta)
    frames = _Frames(match, left_out)
    for index, record in records:
        frames.add(index, record)
    is_text, event_records = events if events is not None else (False, ())
    event_rows = map_events(
        event_records,
        is_text=is_text,
        game_id=match.game_id,
        home_team_id=match.home_team_id,
        away_team_id=match.away_team_id,
        period_zero_us=_PERIOD_ZERO_US,
        left_out=left_out,
    )
    tables: dict[str, pa.Table] = {
        "metadata": _metadata_table(meta, match),
        "teams": _teams_table(meta, match),
        **_player_tables(meta, match),
        "persons": _persons_table(meta, match, left_out),
        "periods": _periods_table(match, frames.periods, event_rows),
        "periods_skillcorner": _periods_skillcorner_table(meta, match),
        # The tracking tables are built without the off-pitch mark; mark_tables sets it (ADR-144).
        "tracking": _table(frames.tracking, TRACKING, unmarked(TRACKING)),
        "tracking_repeats": _table(frames.repeats, TRACKING_REPEATS, unmarked(TRACKING_REPEATS)),
        "tracking_unidentified": unmarked(TRACKING_UNIDENTIFIED).empty_table(),  # each player by its own id
        "officials_tracking": OFFICIALS_TRACKING.schema.empty_table(),
        "events": _table(event_rows.events, EVENTS),
        "events_skillcorner": _table(event_rows.provider, EVENTS_SKILLCORNER),
        "frames_skillcorner": _table(frames.frames, FRAMES_SKILLCORNER),
        "match_information_skillcorner": _match_information_table(meta, match),
        "left_out": left_out.table(),
    }
    tables = anchor_periods(  # the keeper anchor of ADR-035: it checks each period's home_team_side direction
        tables,
        home_team_id=match.home_team_id,
        positioned={
            "tracking": ("x", "y"),
            "tracking_repeats": ("x", "y"),
            "frames_skillcorner": tuple(f"image_corners_projection_{name}" for name in IMAGE_CORNERS),
        },
    )
    tables = mark_tables(tables, match.game_id, on_pitch_codes(tables, _PERIOD_ZERO_US))
    declared = (
        METADATA,
        TEAMS,
        PLAYERS,
        PLAYERS_SKILLCORNER,
        PLAYER_PERIODS_SKILLCORNER,
        PLAYER_SEQUENCES_SKILLCORNER,
        PERSONS,
        PERIODS,
        PERIODS_SKILLCORNER,
        TRACKING,
        TRACKING_REPEATS,
        TRACKING_UNIDENTIFIED,
        TRACKING_ABSENT,
        OFFICIALS_TRACKING,
        EVENTS,
        EVENTS_SKILLCORNER,
        FRAMES_SKILLCORNER,
        MATCH_INFORMATION_SKILLCORNER,
        LEFT_OUT,
    )
    check_tables(tables, {t.name: t for t in declared}, PROVIDER, {"events": {"type": EVENT_TYPES}})
    report = IngestReport(
        records_read=frames.records + event_rows.records,
        rows_written={name: table.num_rows for name, table in tables.items()},
        left_out=left_out.counts(),
        unchecked_periods=count_unchecked(tables["periods"]),
        unoriented_periods=count_unoriented(tables["periods"]),
    )
    return MatchTables(tables=tables, report=report)
