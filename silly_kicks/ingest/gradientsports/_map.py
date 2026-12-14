"""The Gradient Sports map: one match's parsed metadata, roster, tracking and event records in, typed tables out
(ADR-142).

The map is pure: it reads no file (:mod:`silly_kicks.ingest.gradientsports._read` does) and returns each table after
the four checks of :func:`~silly_kicks.ingest.checks.check_tables`.

- Each held field has one home: a column of a common table (``metadata``, ``teams``, ``players``, ``periods``,
  ``tracking``, ``tracking_repeats``) or of a GS provider table (``match_information_gradientsports``,
  ``frames_gradientsports``, ``tracking_smoothed_gradientsports``, ``tracking_game_events_gradientsports``,
  ``tracking_possession_events_gradientsports``). GS has no person who is not a player and no officials' frames:
  ``persons`` and ``officials_tracking`` have no rows.
- The event records: ``events``, ``events_gradientsports`` and ``event_players_gradientsports``, by the rules of
  :mod:`silly_kicks.ingest.gradientsports._events` (no events file: no rows). Their positions and the event players'
  positions take the FINAL direction of their period, after the keeper anchor below, as tracking (C-390). A period
  with events and no tracking rows has a ``periods`` row from its events (no frame; it starts at 0, its zero; its end
  the latest event time of a first copy; ``zero_source`` ``kickoff``, or ``first_event`` for the shoot-out).
- ``tracking``: the raw ``homePlayers``, ``awayPlayers`` and ``balls`` objects, one row per object; the ball is a row
  in each frame (null position where the record holds no ball). A player's id is the roster ``player.id`` of its
  team's ``jerseyNum``. ``timestamp`` is ``periodElapsedTime`` (the period clock, so each period's zero is 0:
  ``zero_source`` ``period_clock``). ``visibility`` VISIBLE / ESTIMATED is ``is_detected`` true / false;
  ``confidence`` is lower case; ``speed`` is the player's ``speed`` where the file gives one.
- A repeated ``(period, frameNum)`` record: the first copy is in ``tracking``, each later copy in ``tracking_repeats``
  with its ``copy_index`` (1, 2, ...); its provider rows carry the same ``copy_index``. The rows of ``tracking`` alone
  set each period's bounds (``periods``): a repeat never moves them, so no bound is a time that ``tracking`` lacks.
- Orientation ``static_home_away``: the home team attacks to positive x in each period. ``homeTeamStartLeft`` gives
  periods 1 and 2, ``homeTeamStartLeftExtraTime`` periods 3 and 4. Each row of a period in which the home team plays
  right to left is reflected, (x, y) → (-x, -y), the smoothed positions too. In a period with no provider direction
  (a null flag; period 5) the keepers alone give its direction (``direction_source`` ``keeper_only``, the owner's
  decision of 2026-12-12), or, with nothing to check (period 5), its rows have null ``x`` and ``y``. Then the keeper
  anchor of ADR-035 checks each of periods 1 to 4 with a provider direction
  (:mod:`silly_kicks.ingest._anchor`).
- The team-list swap (the owner's decision of 2026-12-13, option A, relayed as C-394; C-398, C-402, C-404): in some
  periods the provider puts each team's positions in the other team's list. The test of :mod:`._swap` reads the
  player on the ball in the events file. A swapped period has its lists put back under the right teams, keeps the
  provider's direction, and is marked (``periods.team_lists_swapped``); a shoot-out row follows the period its
  record comes from. Where the keeper check disagrees with the flag and the test decides "not swapped", the anchor
  reverses and reflects the period (``keeper_anchor``); where the test cannot decide (no events file, or fewer
  than 30 votes), the period has no certain direction: null direction and positions, counted in
  ``unoriented_periods``. Held: the extra-time flag is right in 10 of 10 extra-time periods (5 matches); each of
  the 4 keeper disagreements (10506 and 10517, periods 3 and 4) is a swap.
- The ``game_event`` and ``possession_event`` records that frames carry: one row per id. A frame whose copy differs
  from the first copy of its id is a damaged file, because the row cannot hold a second value.
- The delivery facts of the tracking file (``generatedTime``, ``smoothedTime``, ``version``) are columns of the match
  information row; a second, other value of one of them is a damaged file. ``gameRefId`` is the match id: its home is
  ``metadata.game_id`` by a check, and another value is a record of another match (a damaged file).
- New content (a field that the declared structure does not know): the record keeps its rows, and a ``left_out`` row
  (reason ``undeclared_field``) holds the whole record. A frame record with no ``period`` (``no_period``), no
  ``periodElapsedTime`` (``no_time``), a ``period`` outside the domain (``period_outside_domain``) or an event id with
  no integer form (``id_not_integer``) has no row; ``left_out`` holds it.
- A damaged file stops the match with :class:`GradientsportsFileError`: a value that does not read as its kind or
  domain, a record with no key value, a record of another match, a jersey with no roster player, a roster that holds
  one team's shirt number twice, more than one ball in a record, or a metadata file with other than one pitch.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import pyarrow as pa

from silly_kicks.ingest._anchor import (
    ANCHORED_PERIODS,
    anchor_periods,
    count_unchecked,
    count_unoriented,
    keeper_mirrored,
)
from silly_kicks.ingest._anchor import oriented as _oriented
from silly_kicks.ingest._json_fields import FieldReader, undeclared
from silly_kicks.ingest._on_pitch import mark_tables, unmarked
from silly_kicks.ingest.checks import check_tables
from silly_kicks.ingest.gradientsports import _values as v
from silly_kicks.ingest.gradientsports._errors import GradientsportsFileError
from silly_kicks.ingest.gradientsports._events import SHOOTOUT_PERIOD, EventRows, map_events, orient_event_rows
from silly_kicks.ingest.gradientsports._read import METADATA_SOURCE, ROSTER_SOURCE, TRACKING_SOURCE
from silly_kicks.ingest.gradientsports._spans import on_pitch_codes
from silly_kicks.ingest.gradientsports._swap import decisions, event_votes, swap_sides
from silly_kicks.ingest.gradientsports._tables import (
    ATTACKING_DIRECTION_CODES,
    ATTACKING_DIRECTION_PATH,
    CONFIDENCE,
    EVENT_PLAYERS_GRADIENTSPORTS,
    EVENT_TYPES,
    EVENTS_GRADIENTSPORTS,
    FRAMES_GRADIENTSPORTS,
    MATCH_INFORMATION_GRADIENTSPORTS,
    TRACKING_GAME_EVENTS_GRADIENTSPORTS,
    TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS,
    TRACKING_SMOOTHED_GRADIENTSPORTS,
    TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS,
)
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

__all__ = ["DECLARED_METADATA", "DECLARED_ROSTER", "DECLARED_TRACKING", "PROVIDER", "map_match"]

PROVIDER = "gradientsports"
_BALL = "ball"

# The declared structure of each file: a mapping is an object (its declared keys), a one-item list a list of that
# item, None a value. A key that it does not know is new content.
DECLARED_METADATA: Mapping[str, object] = {
    "id": None,
    "date": None,
    "season": None,
    "week": None,
    "fps": None,
    "videoUrl": None,
    "competition": {"id": None, "name": None},
    "homeTeam": {"id": None, "name": None, "shortName": None},
    "awayTeam": {"id": None, "name": None, "shortName": None},
    "homeTeamKit": dict.fromkeys(("name", "primaryColor", "primaryTextColor", "secondaryColor", "secondaryTextColor")),
    "awayTeamKit": dict.fromkeys(("name", "primaryColor", "primaryTextColor", "secondaryColor", "secondaryTextColor")),
    "homeTeamStartLeft": None,
    "homeTeamStartLeftExtraTime": None,
    "startPeriod1": None,
    "endPeriod1": None,
    "startPeriod2": None,
    "endPeriod2": None,
    "period1": None,
    "period2": None,
    "halfPeriod": None,
    "stadium": {
        "id": None,
        "name": None,
        "pitches": [dict.fromkeys(("id", "length", "width", "startDate", "endDate"))],
    },
}
"""The declared structure of the metadata file's match object."""

DECLARED_ROSTER: Mapping[str, object] = {
    "player": {"id": None, "nickname": None},
    "team": {"id": None, "name": None},
    "positionGroupType": None,
    "shirtNumber": None,
    "started": None,
}
"""The declared structure of one roster record."""

_GAME_EVENT: tuple[tuple[str, Callable[[object], object]], ...] = (
    ("game_event_type", v.code),
    ("formatted_game_clock", v.text),
    ("player_id", integer_id_text),
    ("player_name", v.text),
    ("shirt_number", v.count),
    ("position_group_type", v.code),
    ("team_id", integer_id_text),
    ("team_name", v.text),
    ("start_time", v.seconds_us),
    ("end_time", v.seconds_us),
    ("duration", v.seconds_us),
    ("inserted_at", v.date_time_us),
    ("updated_at", v.date_time_us),
    ("video_url", v.text),
    ("home_team", v.flag),
    ("sequence", v.count),
    ("home_ball", v.flag),
    ("start_frame", v.count),
    ("end_frame", v.count),
)
_POSSESSION_EVENT: tuple[tuple[str, Callable[[object], object]], ...] = (
    ("game_event_id", integer_id_text),
    ("possession_event_type", v.code),
    ("formatted_game_clock", v.text),
    ("start_time", v.seconds_us),
    ("inserted_at", v.date_time_us),
    ("updated_at", v.date_time_us),
    ("start_frame", v.count),
)
_PLAYER = dict.fromkeys(("jerseyNum", "confidence", "visibility", "x", "y", "speed"))
_SMOOTHED_PLAYER = dict.fromkeys(("jerseyNum", "confidence", "visibility", "x", "y"))
_BALL_OBJECT = dict.fromkeys(("visibility", "x", "y", "z"))
_DELIVERY: tuple[tuple[str, str, Callable[[object], object]], ...] = (
    ("gameRefId", "game_ref_id", integer_id_text),
    ("generatedTime", "generated_time", v.instant_us),
    ("smoothedTime", "smoothed_time", v.instant_us),
    ("version", "version", v.text),
)
DECLARED_TRACKING: Mapping[str, object] = {
    **{name: None for name, _, _ in _DELIVERY},
    "videoTimeMs": None,
    "frameNum": None,
    "period": None,
    "periodElapsedTime": None,
    "periodGameClockTime": None,
    "homePlayers": [_PLAYER],
    "awayPlayers": [_PLAYER],
    "homePlayersSmoothed": [_SMOOTHED_PLAYER],
    "awayPlayersSmoothed": [_SMOOTHED_PLAYER],
    "balls": [_BALL_OBJECT],
    "ballsSmoothed": _BALL_OBJECT,
    "game_event_id": None,
    "possession_event_id": None,
    "game_event": {"game_id": None, **{name: None for name, _ in _GAME_EVENT}},
    "possession_event": {"game_id": None, **{name: None for name, _ in _POSSESSION_EVENT}},
}
"""The declared structure of one tracking record."""

_VISIBILITY = {"VISIBLE": True, "ESTIMATED": False}


# The shared JSON field readers, raising the GS file error (they name the file, the record and the field).
_FIELDS = FieldReader(GradientsportsFileError)
_undeclared = undeclared
_read = _FIELDS.read
_required = _FIELDS.required
_object = _FIELDS.object
_list = _FIELDS.list


@dataclass(frozen=True)
class _Match:
    game_id: str
    home_team_id: str
    away_team_id: str
    start_left: bool | None
    start_left_extra_time: bool | None
    player_of_jersey: Mapping[tuple[str, int], str]

    def home_attacks_right(self, period: int) -> bool | None:
        flag = {1: self.start_left, 2: self.start_left, 3: self.start_left_extra_time, 4: self.start_left_extra_time}
        start_left = flag.get(period)
        if start_left is None:
            return None
        return start_left if period in (1, 3) else not start_left


# --------------------------------------------------------------------------------------------- metadata and roster


def _match(meta: Mapping[str, object], roster: Sequence[Mapping[str, object]]) -> _Match:
    home = _object(meta.get("homeTeam"), METADATA_SOURCE, "match", "homeTeam")
    away = _object(meta.get("awayTeam"), METADATA_SOURCE, "match", "awayTeam")
    match = _Match(
        game_id=_required(integer_id_text, meta.get("id"), METADATA_SOURCE, "match", "id"),
        home_team_id=_required(integer_id_text, home.get("id"), METADATA_SOURCE, "match", "homeTeam.id"),
        away_team_id=_required(integer_id_text, away.get("id"), METADATA_SOURCE, "match", "awayTeam.id"),
        start_left=_read(v.flag, meta.get("homeTeamStartLeft"), METADATA_SOURCE, "match", "homeTeamStartLeft"),
        start_left_extra_time=_read(
            v.flag, meta.get("homeTeamStartLeftExtraTime"), METADATA_SOURCE, "match", "homeTeamStartLeftExtraTime"
        ),
        player_of_jersey={},
    )
    names = {
        match.home_team_id: _required(v.text, home.get("name"), METADATA_SOURCE, "match", "homeTeam.name"),
        match.away_team_id: _required(v.text, away.get("name"), METADATA_SOURCE, "match", "awayTeam.name"),
    }
    jerseys: dict[tuple[str, int], str] = {}
    for i, item in enumerate(roster):
        record = f"record {i}"
        player = _object(item.get("player"), ROSTER_SOURCE, record, "player")
        team = _object(item.get("team"), ROSTER_SOURCE, record, "team")
        team_id = _required(integer_id_text, team.get("id"), ROSTER_SOURCE, record, "team.id")
        if team_id not in names:
            raise GradientsportsFileError(ROSTER_SOURCE, record, "team.id", f"{team_id!r} is not a team of the match")
        if team.get("name") != names[team_id]:
            raise GradientsportsFileError(
                ROSTER_SOURCE, record, "team.name", f"{team.get('name')!r} is not the metadata name of its team"
            )
        shirt = _required(v.count, item.get("shirtNumber"), ROSTER_SOURCE, record, "shirtNumber")
        if (team_id, shirt) in jerseys:
            raise GradientsportsFileError(ROSTER_SOURCE, record, "shirtNumber", f"{shirt} is held twice in its team")
        jerseys[(team_id, shirt)] = _required(integer_id_text, player.get("id"), ROSTER_SOURCE, record, "player.id")
    return replace(match, player_of_jersey=jerseys)


def _pitch(meta: Mapping[str, object]) -> Mapping[str, object]:
    stadium = _object(meta.get("stadium"), METADATA_SOURCE, "match", "stadium")
    pitches = _list(stadium.get("pitches"), METADATA_SOURCE, "match", "stadium.pitches")
    if len(pitches) != 1:
        raise GradientsportsFileError(
            METADATA_SOURCE, "match", "stadium.pitches", f"holds {len(pitches)} pitches: one per file"
        )
    return _object(pitches[0], METADATA_SOURCE, "match", "stadium.pitches[0]")


def _metadata_table(meta: Mapping[str, object], match: _Match, speed_given: bool) -> pa.Table:
    pitch = _pitch(meta)
    home = _object(meta.get("homeTeam"), METADATA_SOURCE, "match", "homeTeam")
    away = _object(meta.get("awayTeam"), METADATA_SOURCE, "match", "awayTeam")
    row = {
        "provider": PROVIDER,
        "game_id": match.game_id,
        "game_date": _read(v.day, meta.get("date"), METADATA_SOURCE, "match", "date"),
        "home_team": home.get("name"),
        "home_team_id": match.home_team_id,
        "away_team": away.get("name"),
        "away_team_id": match.away_team_id,
        "pitch_length": _required(v.real, pitch.get("length"), METADATA_SOURCE, "match", "stadium.pitches[].length"),
        "pitch_width": _required(v.real, pitch.get("width"), METADATA_SOURCE, "match", "stadium.pitches[].width"),
        "fps": _read(v.real, meta.get("fps"), METADATA_SOURCE, "match", "fps"),
        "version": None,
        "coordinate_system": "cdf",
        "orientation": "static_home_away",
        "pitch_size_source": "provider",
        "z_source": "measured",
        "speed_source": "native" if speed_given else "absent",
        "schema_version": SCHEMA_VERSION,
        "source_file_id": None,
    }
    return pa.Table.from_pylist([row], schema=METADATA.schema)


def _teams_table(meta: Mapping[str, object], match: _Match) -> pa.Table:
    rows = [
        {
            "game_id": match.game_id,
            "team_id": team_id,
            "name": _object(meta.get(key), METADATA_SOURCE, "match", key).get("name"),
            "ground": ground,
        }
        for key, team_id, ground in (("homeTeam", match.home_team_id, "home"), ("awayTeam", match.away_team_id, "away"))
    ]
    return pa.Table.from_pylist(rows, schema=TEAMS.schema)


def _players_table(roster: Sequence[Mapping[str, object]], match: _Match) -> pa.Table:
    rows = []
    for i, item in enumerate(roster):
        record = f"record {i}"
        player = _object(item.get("player"), ROSTER_SOURCE, record, "player")
        team = _object(item.get("team"), ROSTER_SOURCE, record, "team")
        position = _read(v.code, item.get("positionGroupType"), ROSTER_SOURCE, record, "positionGroupType")
        rows.append(
            {
                "game_id": match.game_id,
                "team_id": integer_id_text(team.get("id")),
                "player_id": integer_id_text(player.get("id")),
                "name": None,
                "nickname": _read(v.text, player.get("nickname"), ROSTER_SOURCE, record, "player.nickname"),
                "first_name": None,
                "last_name": None,
                "jersey_number": v.count(item.get("shirtNumber")),
                "position": position,
                "is_starter": _read(v.flag, item.get("started"), ROSTER_SOURCE, record, "started"),
                "minutes_played": None,
                "minutes_ball_in_play": None,
                "minutes_in_possession": None,
                "minutes_out_possession": None,
                "is_goalkeeper": position == "GK",
                "is_goalkeeper_source": "native",
            }
        )
    return pa.Table.from_pylist(rows, schema=PLAYERS.schema)


def _match_information_row(meta: Mapping[str, object], match: _Match) -> dict[str, object]:
    pitch = _pitch(meta)
    competition = _object(meta.get("competition"), METADATA_SOURCE, "match", "competition")
    stadium = _object(meta.get("stadium"), METADATA_SOURCE, "match", "stadium")

    def read(read: Callable[[object], object], value: object, field: str) -> object:
        return _read(read, value, METADATA_SOURCE, "match", field)

    row: dict[str, object] = {
        "game_id": match.game_id,
        "competition_id": read(integer_id_text, competition.get("id"), "competition.id"),
        "competition_name": read(v.text, competition.get("name"), "competition.name"),
        "season": read(v.text, meta.get("season"), "season"),
        "week": read(v.count, meta.get("week"), "week"),
        "date_time": read(v.kickoff_instant_us, meta.get("date"), "date"),
        "stadium_id": read(integer_id_text, stadium.get("id"), "stadium.id"),
        "stadium_name": read(v.text, stadium.get("name"), "stadium.name"),
        "pitch_id": read(integer_id_text, pitch.get("id"), "stadium.pitches[].id"),
        "pitch_start_date": read(v.day, pitch.get("startDate"), "stadium.pitches[].startDate"),
        "pitch_end_date": read(v.day, pitch.get("endDate"), "stadium.pitches[].endDate"),
        "video_url": read(v.text, meta.get("videoUrl"), "videoUrl"),
        "half_period": read(v.seconds_us, meta.get("halfPeriod"), "halfPeriod"),
        "home_team_start_left": match.start_left,
        "home_team_start_left_extra_time": match.start_left_extra_time,
    }
    for n in (1, 2):
        row[f"start_period{n}"] = read(v.seconds_us, meta.get(f"startPeriod{n}"), f"startPeriod{n}")
        row[f"end_period{n}"] = read(v.seconds_us, meta.get(f"endPeriod{n}"), f"endPeriod{n}")
        row[f"period{n}"] = read(v.minutes_us, meta.get(f"period{n}"), f"period{n}")
    for ground in ("home", "away"):
        team = _object(meta.get(f"{ground}Team"), METADATA_SOURCE, "match", f"{ground}Team")
        kit = _object(meta.get(f"{ground}TeamKit"), METADATA_SOURCE, "match", f"{ground}TeamKit")
        row[f"{ground}_short_name"] = read(v.text, team.get("shortName"), f"{ground}Team.shortName")
        for name, key in (
            ("kit_name", "name"),
            ("kit_primary_color", "primaryColor"),
            ("kit_primary_text_color", "primaryTextColor"),
            ("kit_secondary_color", "secondaryColor"),
            ("kit_secondary_text_color", "secondaryTextColor"),
        ):
            row[f"{ground}_{name}"] = read(v.text, kit.get(key), f"{ground}TeamKit.{key}")
    return row


# --------------------------------------------------------------------------------------------------------- frames


@dataclass
class _Period:
    first_frame: int
    last_frame: int
    end_us: int


class _Frames:
    """The rows of the tracking file, built record by record."""

    def __init__(self, match: _Match, left_out: LeftOutRows, swapped: frozenset[int] = frozenset()) -> None:
        self.match = match
        self.left_out = left_out
        self.swapped = swapped  # the periods whose team lists the provider gives swapped (C-394, C-409)
        self.tracking: list[tuple[object, ...]] = []
        self.repeats: list[tuple[object, ...]] = []
        self.unidentified: list[tuple[object, ...]] = []
        self.smoothed_unidentified: list[tuple[object, ...]] = []
        self.frames: list[tuple[object, ...]] = []
        self.smoothed: list[tuple[object, ...]] = []
        self.game_events: dict[str, tuple[object, ...]] = {}
        self.possession_events: dict[str, tuple[object, ...]] = {}
        self.delivery: dict[str, object] = {}
        self.periods: dict[int, _Period] = {}
        self.copies: Counter[tuple[int, int]] = Counter()
        self.records = 0
        self.speed_given = False

    def add(self, index: int, record: Mapping[str, object]) -> None:
        self.records += 1
        where = f"record {index}"
        self._delivery(record, where)
        frame_id = _required(v.count, record.get("frameNum"), TRACKING_SOURCE, where, "frameNum")
        period = _read(v.count, record.get("period"), TRACKING_SOURCE, where, "period")
        ids: tuple[str | None, str | None] = (None, None)
        if period is None:
            reason: str | None = "no_period"
        elif period not in PERIOD_IDS:
            reason = "period_outside_domain"
        elif record.get("periodElapsedTime") is None:
            reason = "no_time"
        else:
            try:
                ids = (integer_id_text(record.get("game_event_id")), integer_id_text(record.get("possession_event_id")))
                reason = None
            except IdNotIntegerError:
                reason = "id_not_integer"
        if reason is not None or period is None:  # one left_out row, with the reason that takes the row away
            self.left_out.add(TRACKING_SOURCE, reason or "no_period", index, record)
            return
        if _undeclared(record, DECLARED_TRACKING):
            self.left_out.add(TRACKING_SOURCE, "undeclared_field", index, record)
        self._rows(record, where, period, frame_id, ids)

    def _delivery(self, record: Mapping[str, object], where: str) -> None:
        for name, column, read in _DELIVERY:
            value = record.get(name)
            if value is None:
                continue
            typed = _read(read, value, TRACKING_SOURCE, where, name)
            if column == "game_ref_id":  # its home is metadata.game_id, by this check
                if typed != self.match.game_id:
                    raise GradientsportsFileError(
                        TRACKING_SOURCE, where, name, f"{value!r} is not the match {self.match.game_id!r}"
                    )
                continue
            if column in self.delivery and self.delivery[column] != typed:
                raise GradientsportsFileError(
                    TRACKING_SOURCE, where, name, f"{value!r} is a second value of a fact given once per file"
                )
            self.delivery[column] = typed

    def _rows(
        self, record: Mapping[str, object], where: str, period: int, frame_id: int, ids: tuple[str | None, str | None]
    ) -> None:
        match = self.match
        timestamp = _required(
            v.seconds_us, record.get("periodElapsedTime"), TRACKING_SOURCE, where, "periodElapsedTime"
        )
        copy_index = self.copies[(period, frame_id)]
        self.copies[(period, frame_id)] += 1
        direction = match.home_attacks_right(period)
        frame_key = (match.game_id, period, frame_id, copy_index)
        if copy_index == 0:  # the rows of `tracking` alone set a period's bounds; a repeat never moves them
            span = self.periods.get(period)
            if span is None:
                self.periods[period] = _Period(frame_id, frame_id, timestamp)
            else:
                span.first_frame = min(span.first_frame, frame_id)
                span.last_frame = max(span.last_frame, frame_id)
                span.end_us = max(span.end_us, timestamp)
        target = self.tracking if copy_index == 0 else self.repeats
        tail = () if copy_index == 0 else (copy_index,)

        balls = _list(record.get("balls"), TRACKING_SOURCE, where, "balls")
        if len(balls) > 1:
            raise GradientsportsFileError(TRACKING_SOURCE, where, "balls", f"holds {len(balls)} balls: one per record")
        ball = _object(balls[0], TRACKING_SOURCE, where, "balls[0]") if balls else {}
        x, y = _oriented(
            _read(v.real, ball.get("x"), TRACKING_SOURCE, where, "balls[].x"),
            _read(v.real, ball.get("y"), TRACKING_SOURCE, where, "balls[].y"),
            direction,
        )
        target.append(
            (
                match.game_id,
                frame_id,
                period,
                timestamp,
                None,
                None,
                _BALL,
                _BALL,
                x,
                y,
                _read(v.real, ball.get("z"), TRACKING_SOURCE, where, "balls[].z"),
                None,
                self._visibility(ball.get("visibility"), where, "balls[].visibility"),
                None,
                None,
                *tail,
            )
        )
        swapped = period in self.swapped
        for side, team_id in self._sides(swapped):
            field = f"{side}Players"
            seen: set[object] = set()
            for item in _list(record.get(field), TRACKING_SOURCE, where, field):
                player = _object(item, TRACKING_SOURCE, where, field)
                if swapped:  # the list's positions are of the other team; its label names no player (C-409)
                    row = self._unidentified(
                        player, where, field, (match.game_id, frame_id, period, timestamp), team_id, direction
                    )
                    if row[-1] in seen:  # one row per label, team and frame (the key): a second is damage
                        raise GradientsportsFileError(
                            TRACKING_SOURCE, where, f"{field}[].jerseyNum", f"{row[-1]!r} is held twice"
                        )
                    seen.add(row[-1])
                    self.unidentified.append((*row, copy_index))
                    continue
                player_id = self._player(team_id, player.get("jerseyNum"), where, field)
                if player_id in seen:  # one row per player and frame (the `tracking` key): a second is damage
                    raise GradientsportsFileError(
                        TRACKING_SOURCE, where, f"{field}[].jerseyNum", f"{player.get('jerseyNum')!r} is held twice"
                    )
                seen.add(player_id)
                speed = _read(v.real, player.get("speed"), TRACKING_SOURCE, where, f"{field}[].speed")
                self.speed_given = self.speed_given or speed is not None
                x, y = _oriented(
                    _read(v.real, player.get("x"), TRACKING_SOURCE, where, f"{field}[].x"),
                    _read(v.real, player.get("y"), TRACKING_SOURCE, where, f"{field}[].y"),
                    direction,
                )
                target.append(
                    (
                        match.game_id,
                        frame_id,
                        period,
                        timestamp,
                        None,
                        None,
                        team_id,
                        player_id,
                        x,
                        y,
                        None,
                        None,
                        self._visibility(player.get("visibility"), where, f"{field}[].visibility"),
                        self._confidence(player.get("confidence"), where, f"{field}[].confidence"),
                        speed,
                        *tail,
                    )
                )
        self.frames.append(
            (
                *frame_key,
                _read(v.milliseconds_us, record.get("videoTimeMs"), TRACKING_SOURCE, where, "videoTimeMs"),
                _read(v.seconds_us, record.get("periodGameClockTime"), TRACKING_SOURCE, where, "periodGameClockTime"),
                *ids,
            )
        )
        self._smoothed(record, where, frame_key, direction, swapped)
        self._event(record.get("game_event"), ids[0], where, "game_event", _GAME_EVENT, self.game_events)
        self._event(
            record.get("possession_event"), ids[1], where, "possession_event", _POSSESSION_EVENT, self.possession_events
        )

    def _sides(self, swapped: bool) -> tuple[tuple[str, str], tuple[str, str]]:
        """Each player list and its team: in a period with swapped lists, each list under the other team."""
        home, away = self.match.home_team_id, self.match.away_team_id
        return (("home", away), ("away", home)) if swapped else (("home", home), ("away", away))

    def _unidentified(
        self,
        player: Mapping[str, object],
        where: str,
        field: str,
        frame: tuple[str, int, int, int],
        team_id: str,
        direction: bool | None,
    ) -> tuple[object, ...]:
        """A row of ``tracking_unidentified`` but its ``copy_index``: the position under its right team, with the
        shirt label as given (last)."""
        label = _required(v.count, player.get("jerseyNum"), TRACKING_SOURCE, where, f"{field}[].jerseyNum")
        speed = _read(v.real, player.get("speed"), TRACKING_SOURCE, where, f"{field}[].speed")
        self.speed_given = self.speed_given or speed is not None
        x, y = _oriented(
            _read(v.real, player.get("x"), TRACKING_SOURCE, where, f"{field}[].x"),
            _read(v.real, player.get("y"), TRACKING_SOURCE, where, f"{field}[].y"),
            direction,
        )
        return (
            *frame,
            None,
            None,
            team_id,
            x,
            y,
            None,
            None,
            self._visibility(player.get("visibility"), where, f"{field}[].visibility"),
            self._confidence(player.get("confidence"), where, f"{field}[].confidence"),
            speed,
            label,
        )

    def _smoothed(
        self,
        record: Mapping[str, object],
        where: str,
        frame_key: tuple[object, ...],
        direction: bool | None,
        swapped: bool = False,
    ) -> None:
        ball = record.get("ballsSmoothed")
        if ball is not None:
            ball = _object(ball, TRACKING_SOURCE, where, "ballsSmoothed")
            x, y = _oriented(
                _read(v.real, ball.get("x"), TRACKING_SOURCE, where, "ballsSmoothed.x"),
                _read(v.real, ball.get("y"), TRACKING_SOURCE, where, "ballsSmoothed.y"),
                direction,
            )
            self.smoothed.append(
                (
                    *frame_key,
                    _BALL,
                    0,
                    x,
                    y,
                    _read(v.real, ball.get("z"), TRACKING_SOURCE, where, "ballsSmoothed.z"),
                    self._visibility(ball.get("visibility"), where, "ballsSmoothed.visibility"),
                    None,
                )
            )
        for side, team_id in self._sides(swapped):
            field = f"{side}PlayersSmoothed"
            seen: Counter[object] = Counter()
            for item in _list(record.get(field), TRACKING_SOURCE, where, field):
                player = _object(item, TRACKING_SOURCE, where, field)
                if swapped:  # under the right team, the label as given (C-409)
                    label = _required(v.count, player.get("jerseyNum"), TRACKING_SOURCE, where, f"{field}[].jerseyNum")
                    x, y = _oriented(
                        _read(v.real, player.get("x"), TRACKING_SOURCE, where, f"{field}[].x"),
                        _read(v.real, player.get("y"), TRACKING_SOURCE, where, f"{field}[].y"),
                        direction,
                    )
                    self.smoothed_unidentified.append(
                        (
                            *frame_key,
                            team_id,
                            label,
                            seen[(team_id, label)],
                            x,
                            y,
                            None,
                            self._visibility(player.get("visibility"), where, f"{field}[].visibility"),
                            self._confidence(player.get("confidence"), where, f"{field}[].confidence"),
                        )
                    )
                    seen[(team_id, label)] += 1
                    continue
                player_id = self._player(team_id, player.get("jerseyNum"), where, field)
                x, y = _oriented(
                    _read(v.real, player.get("x"), TRACKING_SOURCE, where, f"{field}[].x"),
                    _read(v.real, player.get("y"), TRACKING_SOURCE, where, f"{field}[].y"),
                    direction,
                )
                self.smoothed.append(
                    (
                        *frame_key,
                        player_id,
                        seen[player_id],
                        x,
                        y,
                        None,
                        self._visibility(player.get("visibility"), where, f"{field}[].visibility"),
                        self._confidence(player.get("confidence"), where, f"{field}[].confidence"),
                    )
                )
                seen[player_id] += 1

    def _event(
        self,
        value: object,
        event_id: str | None,
        where: str,
        field: str,
        fields: tuple[tuple[str, Callable[[object], object]], ...],
        rows: dict[str, tuple[object, ...]],
    ) -> None:
        if value is None:
            return
        event = _object(value, TRACKING_SOURCE, where, field)
        id_field = f"{field}_id"
        if event_id is None:
            raise GradientsportsFileError(
                TRACKING_SOURCE, where, id_field, f"has no value, but the record holds a {field}"
            )
        game_id = _read(integer_id_text, event.get("game_id"), TRACKING_SOURCE, where, f"{field}.game_id")
        if game_id is not None and game_id != self.match.game_id:  # no game_id: nothing to check (as a DFL MatchId)
            raise GradientsportsFileError(
                TRACKING_SOURCE, where, f"{field}.game_id", f"{game_id!r} is not the match {self.match.game_id!r}"
            )
        row = (
            self.match.game_id,
            event_id,
            *(_read(read, event.get(name), TRACKING_SOURCE, where, f"{field}.{name}") for name, read in fields),
        )
        first = rows.setdefault(event_id, row)
        if first != row:
            names = [name for (name, _), a, b in zip(fields, first[2:], row[2:], strict=True) if a != b]
            raise GradientsportsFileError(
                TRACKING_SOURCE,
                where,
                f"{field}.{names[0]}",
                f"differs from the first copy of {id_field} {event_id}: one row per id cannot hold both",
            )

    def _player(self, team_id: str, jersey: object, where: str, field: str) -> str:
        number = _required(v.count, jersey, TRACKING_SOURCE, where, f"{field}[].jerseyNum")
        player_id = self.match.player_of_jersey.get((team_id, number))
        if player_id is None:
            raise GradientsportsFileError(
                TRACKING_SOURCE, where, f"{field}[].jerseyNum", f"{number} is no roster player of team {team_id}"
            )
        return player_id

    @staticmethod
    def _visibility(value: object, where: str, field: str) -> bool | None:
        code = _read(lambda x: v.code(x, frozenset(_VISIBILITY)), value, TRACKING_SOURCE, where, field)
        return None if code is None else _VISIBILITY[code]

    @staticmethod
    def _confidence(value: object, where: str, field: str) -> str | None:
        code = _read(lambda x: v.code(x, CONFIDENCE), value, TRACKING_SOURCE, where, field)
        return None if code is None else code.lower()


def _table(rows: list[tuple[object, ...]], declared: TableSchema, schema: pa.Schema | None = None) -> pa.Table:
    target = declared.schema if schema is None else schema
    if not rows:
        return target.empty_table()
    columns = list(zip(*rows, strict=True))
    return pa.Table.from_arrays([pa.array(c, type=f.type) for c, f in zip(columns, target, strict=True)], schema=target)


def _periods_table(match: _Match, periods: Mapping[int, _Period], events: EventRows) -> pa.Table:
    """A period's row comes from its ``tracking`` rows; a period with events and no tracking rows takes its end from
    its events, with no frame (C-386)."""
    rows = [
        {
            "game_id": match.game_id,
            "period_id": period,
            "start_frame_id": span.first_frame,
            "end_frame_id": span.last_frame,
            "start_timestamp": 0,
            "end_timestamp": span.end_us,
            "duration": span.end_us,
            "home_attacks_right": match.home_attacks_right(period),
            "direction_source": None,  # set by the keeper anchor
            "team_lists_swapped": None,  # set by the team-list swap test (C-394)
            "zero_source": "period_clock",
        }
        for period, span in periods.items()
    ]
    rows += [
        {
            "game_id": match.game_id,
            "period_id": period,
            "start_frame_id": None,
            "end_frame_id": None,
            "start_timestamp": 0,
            "end_timestamp": end_us,
            "duration": end_us,
            "home_attacks_right": match.home_attacks_right(period),
            "direction_source": None,  # set by the keeper anchor: provider_unchecked, or none with no direction
            "team_lists_swapped": None,  # set by the team-list swap test (C-394)
            "zero_source": events.zero_source[period],
        }
        for period, end_us in events.period_end_us.items()
        if period not in periods
    ]
    return pa.Table.from_pylist(sorted(rows, key=lambda row: row["period_id"]), schema=PERIODS.schema)


def _swap_decisions(match: _Match, event_rows: EventRows, *, events_read: bool) -> dict[int, bool | None]:
    """The team-list swap test (C-394, C-398): for each period of 1 to 4 with usable event records (C-405), ``True``
    where its lists are swapped, ``False`` where they are not, ``None`` where it cannot decide (too few votes). It reads
    the events file only (form N, :mod:`._swap`); with no events file it decides nothing."""
    if not events_read:
        return {}
    votes = event_votes(
        event_rows.events,
        event_rows.players,
        home_team_id=match.home_team_id,
        away_team_id=match.away_team_id,
        periods=ANCHORED_PERIODS,
    )
    return decisions(votes)


def _unsettled(tables: Mapping[str, pa.Table], match: _Match, decided: Mapping[int, bool | None]) -> set[int]:
    """The periods with no certain direction (C-402): the keeper check disagrees with the flag, and the swap test did
    not decide (no events file, or too few votes)."""
    given = dict(
        zip(
            tables["periods"]["period_id"].to_pylist(), tables["periods"]["home_attacks_right"].to_pylist(), strict=True
        )
    )
    return {  # a period with no flag has no direction to disagree with: the keepers alone give it (keeper_only)
        period
        for period, mirrored in keeper_mirrored(tables, home_team_id=match.home_team_id).items()
        if mirrored and given[period] is not None and decided.get(period) is None
    }


def _marked(periods: pa.Table, decided: Mapping[int, bool | None], shootout_source: int | None) -> pa.Table:
    """The swap mark of each period: the test's decision, null where it did not decide; period 5 takes the decision
    of the provider period its records come from (C-404), and null where no record was moved."""

    def mark(period: int) -> bool | None:
        source = shootout_source if period == SHOOTOUT_PERIOD else period
        return None if source is None else decided.get(source)

    index = periods.schema.get_field_index("team_lists_swapped")
    values = pa.array([mark(period) for period in periods["period_id"].to_pylist()], pa.bool_())
    return periods.set_column(index, periods.schema.field("team_lists_swapped"), values)


# ------------------------------------------------------------------------------------------------------------- map


def map_match(
    meta: Mapping[str, object],
    roster: Sequence[Mapping[str, object]],
    records: Iterable[tuple[int, Mapping[str, object]]],
    events: Sequence[Mapping[str, object]] | None = None,
) -> MatchTables:
    """Map one GS match: the metadata match object, the roster records, the tracking records (with their line
    index) and the event records (none: the event tables have no rows) in; each typed table, checked, and the report
    out.

    Raises:
        GradientsportsFileError: for a damaged file (the module rules).
        IngestCheckError: for a table that fails one of the four checks.
    """
    match = _match(meta, roster)
    left_out = LeftOutRows(match.game_id)
    if _undeclared(meta, DECLARED_METADATA):
        left_out.add(METADATA_SOURCE, "undeclared_field", 0, meta)
    for i, item in enumerate(roster):
        if _undeclared(item, DECLARED_ROSTER):
            left_out.add(ROSTER_SOURCE, "undeclared_field", i, item)
    # The events come first: the swap test reads them, and the frames of a swapped period are built with it (C-409).
    # Their left-out rows follow those of the tracking file, as the files are read.
    events_left_out = LeftOutRows(match.game_id)
    event_rows = map_events(
        events or (),
        game_id=match.game_id,
        team_ids=(match.home_team_id, match.away_team_id),
        left_out=events_left_out,
    )
    decided = _swap_decisions(match, event_rows, events_read=events is not None)
    swapped = {period for period, result in decided.items() if result}
    # A shoot-out row, of the events and of the tracking file, takes the decision of the provider's period that its
    # record comes from (C-404). The mark is set before the frames are built, so the shoot-out frames follow it too.
    marked = set(swapped)
    if event_rows.shootout_source in swapped:
        marked.add(SHOOTOUT_PERIOD)
    frames = _Frames(match, left_out, frozenset(marked))
    for index, record in records:
        frames.add(index, record)
    left_out.extend(events_left_out)
    information = _match_information_row(meta, match)
    information.update({column: frames.delivery.get(column) for _, column, _ in _DELIVERY if column != "game_ref_id"})
    tables: dict[str, pa.Table] = {
        "metadata": _metadata_table(meta, match, frames.speed_given),
        "teams": _teams_table(meta, match),
        "players": _players_table(roster, match),
        "persons": PERSONS.schema.empty_table(),
        "periods": _periods_table(match, frames.periods, event_rows),
        # The three tracking tables are built without the off-pitch mark; mark_tables sets it (ADR-144).
        "tracking": _table(frames.tracking, TRACKING, unmarked(TRACKING)),
        "tracking_repeats": _table(frames.repeats, TRACKING_REPEATS, unmarked(TRACKING_REPEATS)),
        "tracking_unidentified": _table(frames.unidentified, TRACKING_UNIDENTIFIED, unmarked(TRACKING_UNIDENTIFIED)),
        "officials_tracking": OFFICIALS_TRACKING.schema.empty_table(),
        "events_gradientsports": _table(event_rows.provider, EVENTS_GRADIENTSPORTS),
        "frames_gradientsports": _table(frames.frames, FRAMES_GRADIENTSPORTS),
        "tracking_smoothed_gradientsports": _table(frames.smoothed, TRACKING_SMOOTHED_GRADIENTSPORTS),
        "tracking_smoothed_unidentified_gradientsports": _table(
            frames.smoothed_unidentified, TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS
        ),
        "tracking_game_events_gradientsports": _table(
            list(frames.game_events.values()), TRACKING_GAME_EVENTS_GRADIENTSPORTS
        ),
        "tracking_possession_events_gradientsports": _table(
            list(frames.possession_events.values()), TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS
        ),
        "match_information_gradientsports": pa.Table.from_pylist(
            [information], schema=MATCH_INFORMATION_GRADIENTSPORTS.schema
        ),
        "left_out": left_out.table(),
    }
    # A swapped tracking period has no player row in `tracking`: no keeper checks it, so its flag stays as given and
    # unchecked (C-409 point 4).
    unsettled = _unsettled(tables, match, decided)
    event_rows.players = swap_sides(event_rows.players, event_rows.player_source_periods, swapped)
    tables = anchor_periods(  # the keeper anchor of ADR-035: it checks each period's flag direction
        tables,
        home_team_id=match.home_team_id,
        unsettled=unsettled,
        positioned={
            "tracking": ("x", "y"),
            "tracking_repeats": ("x", "y"),
            "tracking_unidentified": ("x", "y"),
            "tracking_smoothed_gradientsports": ("x", "y"),
            "tracking_smoothed_unidentified_gradientsports": ("x", "y"),
        },
    )
    tables["periods"] = _marked(tables["periods"], decided, event_rows.shootout_source)
    # The event positions take the FINAL direction of their period, after the anchor, as tracking (C-390).
    final = tables["periods"]
    directions = dict(zip(final["period_id"].to_pylist(), final["home_attacks_right"].to_pylist(), strict=True))
    events_oriented, players_oriented = orient_event_rows(event_rows, directions)
    tables["events"] = _table(events_oriented, EVENTS)
    tables["event_players_gradientsports"] = _table(players_oriented, EVENT_PLAYERS_GRADIENTSPORTS)
    tables = mark_tables(tables, match.game_id, on_pitch_codes(tables, events_read=events is not None))
    declared = (
        METADATA,
        TEAMS,
        PLAYERS,
        PERSONS,
        PERIODS,
        TRACKING,
        TRACKING_REPEATS,
        TRACKING_UNIDENTIFIED,
        TRACKING_ABSENT,
        OFFICIALS_TRACKING,
        EVENTS,
        EVENTS_GRADIENTSPORTS,
        EVENT_PLAYERS_GRADIENTSPORTS,
        FRAMES_GRADIENTSPORTS,
        TRACKING_SMOOTHED_GRADIENTSPORTS,
        TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS,
        TRACKING_GAME_EVENTS_GRADIENTSPORTS,
        TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS,
        MATCH_INFORMATION_GRADIENTSPORTS,
        LEFT_OUT,
    )
    domains = {
        "events": {"type": EVENT_TYPES},
        "events_gradientsports": {ATTACKING_DIRECTION_PATH: ATTACKING_DIRECTION_CODES},
    }
    check_tables(tables, {t.name: t for t in declared}, PROVIDER, domains)
    report = IngestReport(
        records_read=frames.records + event_rows.records,
        rows_written={name: table.num_rows for name, table in tables.items()},
        left_out=left_out.counts(),
        unchecked_periods=count_unchecked(tables["periods"]),
        unoriented_periods=count_unoriented(tables["periods"]),
        swapped_periods=sum(v is True for v in tables["periods"]["team_lists_swapped"].to_pylist()),
    )
    return MatchTables(tables=tables, report=report)
