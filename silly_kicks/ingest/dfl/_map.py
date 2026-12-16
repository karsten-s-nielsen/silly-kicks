"""The DFL pure map: DFL records in, typed Arrow tables out (ADR-142).

The rules:

- Ids: a DFL object id keeps its text; ``EventId`` is written in the integer form. A record whose ``EventId`` has no
  integer form goes whole to ``left_out`` (``id_not_integer``).
- Undeclared content: an event whose type element is not one of :data:`EVENT_TYPES` (or that has none) has no row and
  goes whole to ``left_out`` (``type_outside_domain``). An event or a frame that holds an attribute or element outside
  the declared paths (for a frame, a child element too) keeps its row, which holds each declared path, and also goes
  whole to ``left_out`` (``undeclared_field``). A child of a file's root element
  other than ``<Event>`` (events file) or ``<Positions>`` (positions file) has no row and goes whole to ``left_out``
  (source ``dfl_events_file`` or ``dfl_positions_file``, ``undeclared_field``, ``record_index`` its place among the
  root's children). A child of ``<Positions>`` other than ``<FrameSet>`` and the pitch-size ``<MetaData>`` does too
  (source ``dfl_positions_children``, ``record_index`` its place among the children of ``<Positions>``). A file's root
  or ``<Positions>`` element with an undeclared attribute or non-whitespace text gives one ``left_out`` row (source
  ``dfl_events_root``, ``dfl_positions_root`` or ``dfl_positions_element``, ``undeclared_field``, ``record_index`` its
  place among its siblings) that holds its tag, attributes and text only; so does each ``<Positions>`` after the first
  (its frames each have their row). The text of an event element, a frame or a FrameSet is an undeclared field of its
  record. The match information file has its own rules (:mod:`~silly_kicks.ingest.dfl._match_information`).
  Ingestion never stops a match for one record.
- File-level facts: the delivery attributes of each root and ``Positions@EventTime`` are columns of
  ``match_information_dfl``; the events file's ``RequestId`` is ``metadata.source_file_id``. The pitch-size
  ``<MetaData>`` has its homes by a check: a ``MatchId`` or ``PitchSize`` that is not the match information's
  ``MatchId``, ``PitchX`` or ``PitchY`` is a damaged positions file; an absent ``MatchId`` is not checked, and each
  pitch-size ``<MetaData>`` is checked. A root other than ``PutDataRequest`` is a damaged file.
- Officials: the ball and player frames alone set each period's bounds and zero; a referee frame keeps its row
  where it lies outside them, and a referee frame in a section with no period (no ball or player frame, no kickoff)
  is a damaged file, and so is a player or referee FrameSet whose ``PersonId`` is not a person of its kind in the
  match information. Each referee frame is an ``officials_tracking`` row (``person_id`` its FrameSet's
  ``PersonId``; ``x``, ``y`` in the frame of ``tracking``; ``speed`` the frame's ``S`` in m/s) and an
  ``officials_tracking_dfl`` row (``A``, ``D``, ``M``); a referee frame attribute outside these is an undeclared
  field.
- Frames: a frame with no ``T`` goes to ``left_out`` (``no_time``); each frame of a
  FrameSet whose ``GameSection`` is not a declared section goes to ``left_out`` (``period_outside_domain``). A frame's
  ``record_index`` is its place among all frames of the file, in file order. A FrameSet with an undeclared attribute,
  or a child element that is not a ``<Frame>``, gives one ``left_out`` row (source ``dfl_positions_framesets``,
  ``undeclared_field``) that holds the FrameSet's attributes and that element only: each of its frames has its row.
- A damaged file stops the match with :class:`DflFileError`, which names the file, the record and the field: a value
  that does not read as its kind or domain (a present ``EventTime`` or ``T`` included: each DFL time reads by one
  rule, the same on every supported Python), a record with no key value (``EventId``, ``N``, ``PersonId``, ``TeamId``),
  or no file-level fact (``PitchX``, ``PitchY``, ``MatchId``, ``RequestId``). An event or a FrameSet whose
  ``MatchId`` is not the match information file's ``MatchId`` is damage too.
- Period: the DFL kickoff rule of the released parse (``providers.sportec._event_derivation``): the latest
  ``KickOff`` at or before the event's time. A record with no ``EventTime`` goes to ``left_out`` (``no_time``); one
  before every kickoff goes to ``left_out`` (``no_period``).
- Time base: the zero of a period is the ``T`` of the section's first frame (``zero_source`` ``first_frame``), and
  its end the ``T`` of the last. A period with no frames (no positions file) has its kickoff ``EventTime`` as its zero
  (``kickoff``) and the latest ``EventTime`` of its section's ``FinalWhistle`` as its end; a section with a kickoff,
  no frames and no ``FinalWhistle`` is a damaged events file (:class:`DflFileError`). Times are exact whole
  microseconds.
- Coordinates: CDF metres. Events are origin bottom-left, so x - length/2, y - width/2; frames are centred.
- Orientation ``static_home_away``: the home team attacks to positive x in each period. A period's direction is its
  ``KickOff`` ``TeamLeft``; the second half of each pair takes the swap of the first where it has no ``KickOff``.
  The direction comes from the events file, so it holds with or without a positions file. Each row of a period in
  which the home team plays right to left is reflected, (x, y) → (-x, -y). In a period with no provider direction
  (no ``KickOff`` with a ``TeamLeft``, and no pair: a shoot-out, period 5, has no pair) the keepers alone give its
  direction (``direction_source`` ``keeper_only``, the owner's decision of 2026-12-12;
  :mod:`silly_kicks.ingest._anchor`), or, with nothing to check (period 5, a read with no positions file), its rows
  have null ``x`` and ``y``.
- The actor: the released parse's actor rule (``_dfl_actor_rule``) gives ``player_id``. ``team_id`` is the ``Team``
  attribute of the element that the rule reads, else the player's team in the roster, else null.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime
from typing import TypeVar, cast

import pyarrow as pa

from silly_kicks.ingest._anchor import anchor_periods, count_unchecked, count_unoriented
from silly_kicks.ingest._anchor import oriented as _oriented
from silly_kicks.ingest._on_pitch import mark_tables, unmarked
from silly_kicks.ingest.checks import check_tables
from silly_kicks.ingest.dfl._errors import DflFileError
from silly_kicks.ingest.dfl._event_paths import EVENT_ATTRIBUTE_PATHS, FLAG_ELEMENT_PATHS, TYPE_ONLY_ELEMENTS
from silly_kicks.ingest.dfl._match_information import (
    MATCH_INFORMATION_DFL,
    PLAYERS_DFL,
    match_information_table,
    persons_tables,
)
from silly_kicks.ingest.dfl._read import DflEventRecord, DflEvents, DflFrameSet, DflMatchInformation, DflPositions
from silly_kicks.ingest.dfl._spans import on_pitch_codes
from silly_kicks.ingest.dfl._values import (
    _EPOCH,
    _US,
    _count,
    _flag,
    _instant,
    _instant_us,
    _metres_per_second,
    _real,
    _value,
)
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
    Kind,
    TableSchema,
)
from silly_kicks.providers.sportec._dfl_tables import _SECTION_TO_PERIOD
from silly_kicks.providers.sportec._event_derivation import (
    _collect_kickoffs,
    _dfl_actor_rule,
    _period_outcome,
)

__all__ = ["map_match"]

_T = TypeVar("_T")

PROVIDER = "dfl"
FRAME_RATE = 25.0
"""DFL positions are sampled at 25 Hz (the released parse's ``_FRAME_RATE``)."""

_EVENTS_SOURCE = "dfl_events"
_FRAMES_SOURCE = "dfl_positions"
_FRAMESETS_SOURCE = "dfl_positions_framesets"
_EVENTS_FILE_SOURCE = "dfl_events_file"
_POSITIONS_FILE_SOURCE = "dfl_positions_file"
_POSITIONS_CHILDREN_SOURCE = "dfl_positions_children"
_EVENTS_ROOT_SOURCE = "dfl_events_root"
_POSITIONS_ROOT_SOURCE = "dfl_positions_root"
_POSITIONS_ELEMENT_SOURCE = "dfl_positions_element"
# The declared delivery attributes of each root and of <Positions>: columns of match_information_dfl (the events
# file's RequestId is metadata.source_file_id).
_EVENTS_ROOT_ATTRIBUTES = frozenset(
    {"RequestId", "DataStatus", "MessageTime", "TransmissionComplete", "TransmissionSuspended"}
)
_POSITIONS_ROOT_ATTRIBUTES = frozenset({"RequestId", "MessageTime", "TransmissionComplete", "TransmissionSuspended"})
_POSITIONS_ATTRIBUTES = frozenset({"EventTime"})
_INFO_SOURCE = "dfl_match_information"
_FRAMESET_ATTRIBUTES = frozenset({"GameSection", "MatchId", "TeamId", "PersonId"})
"""The declared attributes of a ``<FrameSet>`` (each attribute that a held positions file holds)."""
_FRAME_REALS = ("X", "Y", "Z", "S", "A", "D", "M")
_FRAME_ATTRIBUTES = frozenset({"N", "T", "X", "Y", "Z", "S", "A", "D", "M", "BallPossession", "BallStatus"})
"""The declared attributes of a ``<Frame>`` (each attribute that a held positions file holds)."""
_OFFICIAL_FRAME_ATTRIBUTES = frozenset({"N", "T", "X", "Y", "S", "A", "D", "M"})
"""The declared attributes of a referee's ``<Frame>`` (each attribute that a held referee frame holds)."""
_REFEREE = "referee"
_BALL = "ball"
_BALL_STATE = {"1": "alive", "0": "dead"}
_POSSESSION_GROUND = {"1": "home", "2": "away"}

_PATH_KINDS: dict[str, Kind] = dict(EVENT_ATTRIBUTE_PATHS)


@dataclass(frozen=True)
class _AdmittedFrames:
    """The frames of one FrameSet that have a row: their places in the FrameSet and their ``T`` in µs."""

    frameset: DflFrameSet
    period_id: int
    base: int
    keep: tuple[int, ...]
    frame_ids: tuple[int, ...]
    t_us: tuple[int, ...]


# ---------------------------------------------------------------------------------------------------- source values


def _event_times(records: Sequence[DflEventRecord]) -> list[datetime | None]:
    """Each record's ``EventTime``: ``None`` where it is absent; :class:`DflFileError` where it does not read."""
    times: list[datetime | None] = []
    for record in records:
        text = record.attributes.get("Event@EventTime")
        if not text:
            times.append(None)
            continue
        try:
            times.append(_instant(text))
        except ValueError as error:
            raise DflFileError(_EVENTS_SOURCE, f"Event {record.index}", "Event@EventTime", str(error)) from None
    return times


# ------------------------------------------------------------------------------------------------- match information


@dataclass(frozen=True)
class _Roster:
    game_id: str
    home_team_id: str
    away_team_id: str
    team_of_player: Mapping[str, str]
    pitch_length: float
    pitch_width: float


def _required(mapping: Mapping[str, str], name: str, source: str, record: str) -> str:
    """A key or file-level value that the file must give; :class:`DflFileError` where it gives none."""
    value = mapping.get(name)
    if not value:
        raise DflFileError(source, record, name, "has no value")
    return value


def _required_real(mapping: Mapping[str, str], name: str, source: str, record: str) -> float:
    text = _required(mapping, name, source, record)
    try:
        return float(text)
    except ValueError:
        raise DflFileError(source, record, name, f"{text!r} does not read as a real number") from None


def _roster(info: DflMatchInformation) -> _Roster:
    general = info.general
    team_of_player: dict[str, str] = {}
    for i, (team, players) in enumerate(info.teams):
        team_id = _required(team, "TeamId", _INFO_SOURCE, f"Team {i}")
        for player in players:
            person = player.get("PersonId")
            if person:
                team_of_player[person] = team_id
    length = _required_real(info.environment, "PitchX", _INFO_SOURCE, "Environment")
    width = _required_real(info.environment, "PitchY", _INFO_SOURCE, "Environment")
    return _Roster(
        game_id=_required(general, "MatchId", _INFO_SOURCE, "General"),
        home_team_id=_required(general, "HomeTeamId", _INFO_SOURCE, "General"),
        away_team_id=_required(general, "GuestTeamId", _INFO_SOURCE, "General"),
        team_of_player=team_of_player,
        pitch_length=length,
        pitch_width=width,
    )


def _game_date(general: Mapping[str, str]) -> date | None:
    """The match date: the date of ``KickoffTime`` as the file writes it (local, before its offset), read by the
    one DFL time rule."""
    kickoff = general.get("KickoffTime")
    if not kickoff:
        return None
    try:
        _instant(kickoff)  # the one rule: a time that does not read is damage
    except ValueError as error:
        raise DflFileError(_INFO_SOURCE, "General", "KickoffTime", str(error)) from None
    return date.fromisoformat(kickoff[:10])


def _metadata_table(info: DflMatchInformation, roster: _Roster, events: DflEvents, *, has_frames: bool) -> pa.Table:
    general = info.general
    row = {
        "provider": PROVIDER,
        "game_id": roster.game_id,
        "game_date": _game_date(general),
        "home_team": _required(general, "HomeTeamName", _INFO_SOURCE, "General"),
        "home_team_id": roster.home_team_id,
        "away_team": _required(general, "GuestTeamName", _INFO_SOURCE, "General"),
        "away_team_id": roster.away_team_id,
        "pitch_length": roster.pitch_length,
        "pitch_width": roster.pitch_width,
        "fps": FRAME_RATE if has_frames else None,
        "version": None,
        "coordinate_system": "cdf",
        "orientation": "static_home_away",
        "pitch_size_source": "provider",
        "z_source": "measured" if has_frames else "absent",
        "speed_source": "native" if has_frames else "absent",
        "schema_version": SCHEMA_VERSION,
        "source_file_id": events.request_id,
    }
    return pa.Table.from_pylist([row], schema=METADATA.schema)


def _teams_table(info: DflMatchInformation, roster: _Roster) -> pa.Table:
    grounds = {"home": "home", "guest": "away"}
    rows = []
    for i, (team, _) in enumerate(info.teams):
        record = f"Team {i}"
        role = _required(team, "Role", _INFO_SOURCE, record)
        if role not in grounds:
            raise DflFileError(_INFO_SOURCE, record, "Role", f"{role!r} is not home or guest")
        rows.append(
            {
                "game_id": roster.game_id,
                "team_id": _required(team, "TeamId", _INFO_SOURCE, record),
                "name": _required(team, "TeamName", _INFO_SOURCE, record),
                "ground": grounds[role],
            }
        )
    return pa.Table.from_pylist(rows, schema=TEAMS.schema)


def _player_value(player: Mapping[str, str], name: str, record: str, read: Callable[[str | None], _T]) -> _T:
    """One player attribute read as its kind; :class:`DflFileError` where it does not read."""
    text = player.get(name)
    try:
        return read(text)
    except ValueError:
        raise DflFileError(_INFO_SOURCE, record, name, f"{text!r} does not read as its kind") from None


def _players_table(info: DflMatchInformation, roster: _Roster) -> pa.Table:
    rows = []
    for i, (team, players) in enumerate(info.teams):
        for j, player in enumerate(players):
            record = f"Team {i} Player {j}"
            first = player.get("FirstName") or None
            last = player.get("LastName") or None
            rows.append(
                {
                    "game_id": roster.game_id,
                    "team_id": _required(team, "TeamId", _INFO_SOURCE, f"Team {i}"),
                    "player_id": _required(player, "PersonId", _INFO_SOURCE, record),
                    "name": " ".join(p for p in (first, last) if p) or None,
                    "nickname": player.get("Shortname") or None,
                    "first_name": first,
                    "last_name": last,
                    "jersey_number": _player_value(player, "ShirtNumber", record, _count),
                    "position": player.get("PlayingPosition") or None,
                    "is_starter": _player_value(player, "Starting", record, _flag),
                    "is_goalkeeper": player.get("PlayingPosition") == "TW",
                    "is_goalkeeper_source": "native",
                }
            )
    return pa.Table.from_pylist(rows, schema=PLAYERS.schema)


# ------------------------------------------------------------------------------------------------------- the periods


@dataclass(frozen=True)
class _Period:
    period_id: int
    zero_us: int
    zero_source: str
    start_frame_id: int | None
    end_frame_id: int | None
    end_us: int
    home_attacks_right: bool | None


def _frame_record(frameset: DflFrameSet, i: int) -> dict[str, object]:
    """The whole record of one frame: its attributes and child elements, and its FrameSet's attributes so that it
    can be found."""
    record: dict[str, object] = {
        "FrameSet": dict(frameset.attributes),
        "Frame": {name: values[i] for name, values in frameset.frames.items() if values[i] is not None},
    }
    if i in frameset.frame_children:
        record["children"] = frameset.frame_children[i]
    return record


def _frameset_record(frameset: DflFrameSet) -> dict[str, object]:
    """A FrameSet's own record: its attributes and its child elements that are not frames (each frame has its row)."""
    record: dict[str, object] = {"FrameSet": dict(frameset.attributes)}
    if frameset.children:
        record["children"] = frameset.children
    return record


def _frame_time_us(text: str | None, memo: dict[str, int], record: str) -> int | None:
    """A frame's ``T`` in µs since the epoch: ``None`` where it is absent; :class:`DflFileError` where it does not
    read."""
    if text is None or text == "":
        return None
    found = memo.get(text)
    if found is None:
        try:
            found = memo[text] = _instant_us(text)
        except ValueError as error:
            raise DflFileError(_FRAMES_SOURCE, record, "T", str(error)) from None
    return found


def _same_match(match_id: str | None, game_id: str, source: str, record: str) -> None:
    """A record that names another match than the match information file is a damaged delivery."""
    if match_id and match_id != game_id:
        raise DflFileError(source, record, "MatchId", f"{match_id!r} is not the match {game_id!r}")


def _is_pitch_metadata(record: Mapping[str, object]) -> bool:
    """The declared form of the held pitch-size ``<MetaData>``: ``MatchId`` and ``Type`` ``pitch-size``, and one
    ``<PitchSize>`` with ``X`` and ``Y`` only. Any other form is new content."""
    attributes = record["attributes"]
    children = record.get("children")
    if record["element"] != "MetaData" or "text" in record or not isinstance(attributes, dict):
        return False
    if set(attributes) - {"MatchId", "Type"} or attributes.get("Type") != "pitch-size":
        return False
    if not isinstance(children, list) or len(children) != 1:
        return False
    (size,) = children
    return (
        size["element"] == "PitchSize"
        and "text" not in size
        and "children" not in size
        and not set(size["attributes"]) - {"X", "Y"}
    )


def _check_pitch_metadata(record: Mapping[str, object], place: int, roster: _Roster) -> None:
    """A pitch-size ``<MetaData>`` of another match, or with another pitch size, is a damaged positions file."""
    label = f"MetaData {place}"
    attributes = cast("dict[str, str]", record["attributes"])  # the declared form: _is_pitch_metadata holds
    children = cast("list[dict[str, dict[str, str]]]", record["children"])
    _same_match(attributes.get("MatchId"), roster.game_id, _FRAMES_SOURCE, label)
    size = {f"PitchSize@{name}": value for name, value in children[0]["attributes"].items()}
    for name, declared, info_name in (("X", roster.pitch_length, "PitchX"), ("Y", roster.pitch_width, "PitchY")):
        value = _required_real(size, f"PitchSize@{name}", _FRAMES_SOURCE, label)
        if value != declared:
            raise DflFileError(
                _FRAMES_SOURCE,
                label,
                f"PitchSize@{name}",
                f"{value} is not the match information {info_name} {declared}",
            )


def _set_aside_file_level(
    events: DflEvents, positions: DflPositions | None, left_out: LeftOutRows, roster: _Roster
) -> None:
    """Send the new file-level content to ``left_out``; check the held pitch-size ``<MetaData>``."""
    for source, elements in (
        (_EVENTS_FILE_SOURCE, events.undeclared_elements),
        (_POSITIONS_FILE_SOURCE, () if positions is None else positions.undeclared_elements),
    ):
        for place, element in elements:
            left_out.add(source, "undeclared_field", place, element)
    tagged: list[tuple[str, int, dict[str, object], frozenset[str]]] = []
    if events.root:
        tagged.append((_EVENTS_ROOT_SOURCE, 0, events.root, _EVENTS_ROOT_ATTRIBUTES))
    if positions is not None:
        if positions.root:
            tagged.append((_POSITIONS_ROOT_SOURCE, 0, positions.root, _POSITIONS_ROOT_ATTRIBUTES))
        for nth, (place, element) in enumerate(positions.positions):  # a second <Positions> has no home
            tagged.append(
                (_POSITIONS_ELEMENT_SOURCE, place, element, _POSITIONS_ATTRIBUTES if nth == 0 else frozenset())
            )
        for place, child in positions.positions_children:
            if _is_pitch_metadata(child):
                _check_pitch_metadata(child, place, roster)
            else:
                left_out.add(_POSITIONS_CHILDREN_SOURCE, "undeclared_field", place, child)
    for source, place, element, held in tagged:
        attributes = element["attributes"]
        if isinstance(attributes, dict) and (set(attributes) - held or "text" in element or not held):
            left_out.add(source, "undeclared_field", place, element)


def _admit_frames(framesets: Sequence[DflFrameSet], left_out: LeftOutRows, game_id: str) -> list[_AdmittedFrames]:
    """Send each frame with no row, or with undeclared content, to ``left_out``; return the frames with a row.

    A referee FrameSet's frames have their rows in ``officials_tracking``; their declared attributes are
    :data:`_OFFICIAL_FRAME_ATTRIBUTES`.
    """
    admitted: list[_AdmittedFrames] = []
    memo: dict[str, int] = {}
    offset = 0
    for ordinal, frameset in enumerate(framesets):
        base, offset = offset, offset + frameset.n_frames
        team = _required(frameset.attributes, "TeamId", _FRAMES_SOURCE, f"FrameSet {ordinal}")
        _same_match(frameset.attributes.get("MatchId"), game_id, _FRAMES_SOURCE, f"FrameSet {ordinal}")
        if team.lower() != _BALL:
            _required(frameset.attributes, "PersonId", _FRAMES_SOURCE, f"FrameSet {ordinal}")
        if set(frameset.attributes) - _FRAMESET_ATTRIBUTES or frameset.children:
            left_out.add(_FRAMESETS_SOURCE, "undeclared_field", ordinal, _frameset_record(frameset))
        period = _SECTION_TO_PERIOD.get(frameset.attributes.get("GameSection", ""))
        if period is None:
            for i in range(frameset.n_frames):
                left_out.add(_FRAMES_SOURCE, "period_outside_domain", base + i, _frame_record(frameset, i))
            continue
        declared = _OFFICIAL_FRAME_ATTRIBUTES if team.lower() == _REFEREE else _FRAME_ATTRIBUTES
        undeclared = [frameset.frames[name] for name in sorted(set(frameset.frames) - declared)]
        missing: list[str | None] = [None] * frameset.n_frames
        times = frameset.frames.get("T", missing)
        numbers = frameset.frames.get("N", missing)
        keep: list[int] = []
        frame_ids: list[int] = []
        t_us: list[int] = []
        for i in range(frameset.n_frames):
            moment = _frame_time_us(times[i], memo, f"Frame {base + i}")
            if moment is None:
                left_out.add(_FRAMES_SOURCE, "no_time", base + i, _frame_record(frameset, i))
                continue
            keep.append(i)
            frame_ids.append(_frame_number(numbers[i], f"Frame {base + i}"))
            t_us.append(moment)
            if i in frameset.frame_children or any(values[i] is not None for values in undeclared):
                left_out.add(_FRAMES_SOURCE, "undeclared_field", base + i, _frame_record(frameset, i))
        admitted.append(_AdmittedFrames(frameset, period, base, tuple(keep), tuple(frame_ids), tuple(t_us)))
    return admitted


def _frame_number(text: str | None, record: str) -> int:
    """A frame's ``N``, the key of its row; :class:`DflFileError` where it has none or it does not read."""
    if text is None or text == "":
        raise DflFileError(_FRAMES_SOURCE, record, "N", "has no value (the key)")
    try:
        return int(text)
    except ValueError:
        raise DflFileError(_FRAMES_SOURCE, record, "N", f"{text!r} does not read as a frame number") from None


def _frame_value_error(frameset: DflFrameSet, i: int, record: str) -> DflFileError | None:
    """Name the field of a frame whose value does not read as a real number, or ``None``."""
    for name in _FRAME_REALS:
        text = frameset.frames.get(name, [None] * frameset.n_frames)[i]
        try:
            _real(text)
        except ValueError:
            return DflFileError(_FRAMES_SOURCE, record, name, f"{text!r} does not read as a real number")
    return None


def _event_value_error(record: DflEventRecord) -> DflFileError | None:
    """Name the declared path of an event whose value does not read as its kind, or ``None``."""
    for path, text in record.attributes.items():
        kind = _PATH_KINDS.get(path)
        if kind is None:
            continue
        try:
            _value(path, kind, text)
        except ValueError as error:
            return DflFileError(_EVENTS_SOURCE, f"Event {record.index}", path, str(error))
    return None


def _check_frame_persons(
    admitted: Iterable[_AdmittedFrames], persons: AbstractSet[tuple[str, str]], team_of_player: Mapping[str, str]
) -> None:
    """Each player or referee FrameSet's ``PersonId`` is a person of its kind in the match information (a player of
    ``players``, a ``Referee``), and a player FrameSet's ``TeamId`` is its player's team; another is a damaged file,
    because its rows would name nobody or put a player in the other team. ``persons`` holds each (``person_id``,
    ``person_kind``) pair: a person is keyed by both, so one id of two kinds does not hide either."""
    for frames in admitted:
        team = frames.frameset.attributes["TeamId"].lower()
        if team == _BALL:
            continue
        expected = "referee" if team == _REFEREE else "player"
        person = frames.frameset.attributes["PersonId"]
        if (person, expected) not in persons:
            raise DflFileError(
                _FRAMES_SOURCE,
                f"Frame {frames.base}",
                "PersonId",
                f"{person!r} is not a {expected} of the match information",
            )
        given = frames.frameset.attributes["TeamId"]  # DFL ids are text: one spelling per id
        if expected == "player" and team_of_player.get(person) != given:
            raise DflFileError(
                _FRAMES_SOURCE, f"Frame {frames.base}", "TeamId", f"{given!r} is not the team of player {person!r}"
            )


def _frame_sections(admitted: Sequence[_AdmittedFrames]) -> dict[int, tuple[int, int, int, int]]:
    """Per period: (first frame number, its T in µs, last frame number, its T in µs), over each FrameSet given (the
    ball and player FrameSets: an official's frame never sets a period's bounds or zero)."""
    spans: dict[int, tuple[int, int, int, int]] = {}
    for frames in admitted:
        if not frames.keep:
            continue
        period = frames.period_id
        numbers = frames.frame_ids
        low = min(range(len(numbers)), key=numbers.__getitem__)
        high = max(range(len(numbers)), key=numbers.__getitem__)
        first = (numbers[low], frames.t_us[low], numbers[high], frames.t_us[high])
        known = spans.get(period)
        if known is None:
            spans[period] = first
        else:
            lo = first if first[0] < known[0] else known
            hi = first if first[2] > known[2] else known
            spans[period] = (lo[0], lo[1], hi[2], hi[3])
    return spans


def _whistles_us(records: Sequence[DflEventRecord], times: Sequence[datetime | None]) -> dict[int, int]:
    """Per section: the latest ``EventTime`` of its ``FinalWhistle`` events, in µs since the epoch."""
    found: dict[int, int] = {}
    for record, moment in zip(records, times, strict=True):
        if record.type != "FinalWhistle" or moment is None or moment.tzinfo is None:
            continue
        period = _SECTION_TO_PERIOD.get(record.attributes.get("FinalWhistle@GameSection", ""))
        if period is not None:
            found[period] = max(found.get(period, 0), (moment - _EPOCH) // _US)
    return found


def _period_without_frames(
    period: int, kickoff_us: int, whistle_us: int | None, home_attacks_right: bool | None
) -> _Period:
    """A period with no frames: its zero is its kickoff and its end its ``FinalWhistle``; no whistle is a damage."""
    if whistle_us is None:
        section = next(name for name, value in _SECTION_TO_PERIOD.items() if value == period)
        raise DflFileError(_EVENTS_SOURCE, f"section {section}", "FinalWhistle", "has no event, so the end is unknown")
    return _Period(period, kickoff_us, "kickoff", None, None, whistle_us, home_attacks_right)


def _directions(records: Sequence[DflEventRecord], home_team_id: str) -> dict[int, bool]:
    """Per period: does the home team attack to positive x (its kickoff's ``TeamLeft`` is the home team)."""
    found: dict[int, bool] = {}
    for record in records:
        if record.type != "KickOff":
            continue
        period = _SECTION_TO_PERIOD.get(record.attributes.get("KickOff@GameSection", ""))
        left = record.attributes.get("KickOff@TeamLeft")
        if period is None or not left or period in found:
            continue
        found[period] = left == home_team_id
    for first, second in ((1, 2), (3, 4)):
        if first in found and second not in found:
            found[second] = not found[first]
        if second in found and first not in found:
            found[first] = not found[second]
    return found


# ------------------------------------------------------------------------------------------------------- the events


def _actor_attributes(record: DflEventRecord) -> dict[str, str]:
    """The attributes the released actor rule reads: a KickOff's nested ``Play``, else the type element."""
    if record.type is None:
        raise ValueError(f"DFL event record {record.index} has no event type element")
    prefix = f"{record.type}/Play@" if record.type == "KickOff" else f"{record.type}@"
    if record.type == "KickOff" and not any(p.startswith(prefix) for p in record.attributes):
        prefix = "KickOff@"
    return {path[len(prefix) :]: value for path, value in record.attributes.items() if path.startswith(prefix)}


def _has_undeclared_content(record: DflEventRecord) -> bool:
    """Does the record hold an attribute path or a bare element outside the declared paths."""
    return any(p not in _PATH_KINDS for p in record.attributes) or any(
        p not in FLAG_ELEMENT_PATHS and p not in TYPE_ONLY_ELEMENTS for p in record.bare_elements
    )


def map_match(
    info: DflMatchInformation,
    events: DflEvents,
    positions: DflPositions | None = None,
) -> MatchTables:
    """Map the records of one DFL match to its typed tables.

    Args:
        info: The match information file.
        events: The events file.
        positions: The positions file; ``None`` where the match has no positions file.

    Returns:
        The tables ``metadata``, ``teams``, ``players``, ``periods``, ``events``, ``events_dfl``, ``tracking``,
        ``tracking_dfl``, ``officials_tracking``, ``officials_tracking_dfl``, ``match_information_dfl``,
        ``persons``, ``players_dfl`` and ``left_out``, and the :class:`IngestReport`. Each table has passed the
        four checks of :func:`~silly_kicks.ingest.checks.check_tables`.

    Raises:
        DflFileError: for a damaged file.
        IngestCheckError: for a table that fails a check (an adapter defect, or damage that no file rule names).

    Examples
    --------
    Map records that the file read gave (``read_dfl_match`` does both steps)::

        from silly_kicks.ingest.dfl._read import read_events, read_match_information, read_positions

        match = map_match(
            read_match_information("info.xml"), read_events("events.xml"), read_positions("positions.xml")
        )
        tracking = match.tables["tracking"]
    """
    from silly_kicks.ingest.dfl import (  # declared on package import
        EVENT_TYPES,
        EVENTS_DFL,
        OFFICIALS_TRACKING_DFL,
        TRACKING_DFL,
    )

    roster = _roster(info)
    left_out = LeftOutRows(roster.game_id)
    framesets = () if positions is None else positions.framesets
    _set_aside_file_level(events, positions, left_out, roster)
    records = events.records

    for record in records:  # a record with no key is a damaged file, before any rule sets it aside
        if not record.attributes.get("Event@EventId"):
            raise DflFileError(_EVENTS_SOURCE, f"Event {record.index}", "Event@EventId", "has no value (the key)")
        _same_match(record.attributes.get("Event@MatchId"), roster.game_id, _EVENTS_SOURCE, f"Event {record.index}")
    times = _event_times(records)
    kickoffs, _, _, _ = _collect_kickoffs(
        [r.type for r in records], [r.attributes.get("KickOff@GameSection", "") for r in records], times
    )
    kickoff_us = {period: (start - _EPOCH) // _US for period, start in kickoffs}
    directions = _directions(records, roster.home_team_id)
    whistles_us = _whistles_us(records, times)
    admitted = _admit_frames(framesets, left_out, roster.game_id)
    referee = [frames for frames in admitted if frames.frameset.attributes["TeamId"].lower() == _REFEREE]
    admitted = [frames for frames in admitted if frames.frameset.attributes["TeamId"].lower() != _REFEREE]
    spans = _frame_sections(admitted)  # the ball and player frames alone set the bounds and the zero

    periods: dict[int, _Period] = {}
    for period in sorted(set(spans) | set(kickoff_us)):
        if period in spans:
            first_n, first_us, last_n, last_us = spans[period]
            periods[period] = _Period(period, first_us, "first_frame", first_n, last_n, last_us, directions.get(period))
        else:
            periods[period] = _period_without_frames(
                period, kickoff_us[period], whistles_us.get(period), directions.get(period)
            )

    event_rows: list[dict[str, object]] = []
    provider_rows: list[dict[str, object]] = []
    copies: dict[str, int] = {}
    half_length = roster.pitch_length / 2
    half_width = roster.pitch_width / 2
    for record, moment in zip(records, times, strict=True):
        if record.type not in EVENT_TYPES:
            left_out.add(_EVENTS_SOURCE, "type_outside_domain", record.index, record.as_record())
            continue
        if moment is None:
            left_out.add(_EVENTS_SOURCE, "no_time", record.index, record.as_record())
            continue
        period_id, _, outcome = _period_outcome(moment, kickoffs)
        if outcome != "ok" or period_id is None:
            reason = "no_time" if outcome in ("unparseable", "incomparable") else "no_period"
            left_out.add(_EVENTS_SOURCE, reason, record.index, record.as_record())
            continue
        try:
            event_id = integer_id_text(record.attributes.get("Event@EventId"))
        except IdNotIntegerError:
            left_out.add(_EVENTS_SOURCE, "id_not_integer", record.index, record.as_record())
            continue
        if event_id is None:  # checked before the loop
            raise AssertionError("unreachable: each record has an EventId")
        period = periods[period_id]
        actor = _actor_attributes(record)
        player = _dfl_actor_rule(record.type, actor) or None  # type: ignore[arg-type]
        copy_index = copies.get(event_id, 0)
        provider_row: dict[str, object] = {"game_id": roster.game_id, "event_id": event_id, "copy_index": copy_index}
        try:
            raw_x = _real(record.attributes.get("Event@X-Position"))
            raw_y = _real(record.attributes.get("Event@Y-Position"))
            frame_id = _count(record.attributes.get("Event@CalculatedFrame"))
            for path, text in record.attributes.items():
                if path in _PATH_KINDS:
                    provider_row[path] = _value(path, _PATH_KINDS[path], text)
        except ValueError as error:
            named = _event_value_error(record)
            if named is None:
                raise
            raise named from error
        x, y = _oriented(
            None if raw_x is None else raw_x - half_length,
            None if raw_y is None else raw_y - half_width,
            period.home_attacks_right,
        )
        copies[event_id] = copy_index + 1
        event_rows.append(
            {
                "game_id": roster.game_id,
                "event_id": event_id,
                "copy_index": copy_index,
                "sequence": record.index,
                "period_id": period_id,
                "timestamp": (moment - _EPOCH) // _US - period.zero_us,
                "team_id": actor.get("Team") or (roster.team_of_player.get(player) if player else None),
                "player_id": player,
                "type": record.type,
                "x": x,
                "y": y,
                "end_x": None,
                "end_y": None,
                "frame_id": frame_id,
            }
        )
        for flag_path in FLAG_ELEMENT_PATHS:
            parent = flag_path.rsplit("/", 1)[0]
            if flag_path in record.bare_elements:
                provider_row[flag_path] = True
            elif record.type == parent or any(p.startswith(f"{parent}@") for p in record.attributes):
                provider_row[flag_path] = False
        provider_rows.append(provider_row)
        if _has_undeclared_content(record):
            left_out.add(_EVENTS_SOURCE, "undeclared_field", record.index, record.as_record())

    persons, players_dfl = persons_tables(info, roster.game_id)
    known = set(zip(persons.column("person_id").to_pylist(), persons.column("person_kind").to_pylist(), strict=True))
    known.update((player, "player") for player in players_dfl.column("player_id").to_pylist())
    _check_frame_persons([*admitted, *referee], known, roster.team_of_player)
    tracking, tracking_dfl = _tracking_tables(admitted, roster, periods, TRACKING_DFL)
    for frames in referee:
        if frames.keep and frames.period_id not in periods:
            raise DflFileError(
                _FRAMES_SOURCE,
                f"Frame {frames.base + frames.keep[0]}",
                "GameSection",
                f"{frames.frameset.attributes.get('GameSection')!r} has referee frames but no ball or player frame "
                "and no kickoff: the period has no zero",
            )
    officials, officials_dfl = _officials_tables(referee, roster, periods, OFFICIALS_TRACKING_DFL)
    tables: dict[str, pa.Table] = {
        "metadata": _metadata_table(info, roster, events, has_frames=bool(framesets)),
        "teams": _teams_table(info, roster),
        "players": _players_table(info, roster),
        "periods": _periods_table(roster, periods),
        "events": pa.Table.from_pylist(event_rows, schema=EVENTS.schema),
        "events_dfl": pa.Table.from_pylist(provider_rows, schema=EVENTS_DFL.schema),
        "tracking": tracking,
        "tracking_dfl": tracking_dfl,
        "tracking_repeats": TRACKING_REPEATS.schema.empty_table(),  # a DFL frame is given once
        "tracking_unidentified": TRACKING_UNIDENTIFIED.schema.empty_table(),  # each player by its own id
        "officials_tracking": officials,
        "officials_tracking_dfl": officials_dfl,
        "match_information_dfl": match_information_table(info, events, positions, roster.game_id, left_out),
        "persons": persons,
        "players_dfl": players_dfl,
        "left_out": left_out.table(),
    }
    tables = anchor_periods(  # the keeper anchor of ADR-035: it checks each period's kickoff-side direction
        tables,
        home_team_id=roster.home_team_id,
        positioned={
            "tracking": ("x", "y"),
            "officials_tracking": ("x", "y"),
            "events": ("x", "y", "end_x", "end_y"),
        },
    )
    # The off-pitch mark (ADR-144): set once, after the frames and events are read and before the checks.
    tables = mark_tables(tables, roster.game_id, on_pitch_codes(tables))
    declared = (
        METADATA,
        TEAMS,
        PLAYERS,
        PERIODS,
        EVENTS,
        EVENTS_DFL,
        TRACKING,
        TRACKING_DFL,
        TRACKING_ABSENT,
        TRACKING_REPEATS,
        TRACKING_UNIDENTIFIED,
        OFFICIALS_TRACKING,
        OFFICIALS_TRACKING_DFL,
        MATCH_INFORMATION_DFL,
        PERSONS,
        PLAYERS_DFL,
        LEFT_OUT,
    )
    check_tables(tables, {t.name: t for t in declared}, PROVIDER, {"events": {"type": EVENT_TYPES}})
    n_frames = sum(fs.n_frames for fs in framesets)
    report = IngestReport(
        records_read=len(records) + n_frames,
        rows_written={name: table.num_rows for name, table in tables.items()},
        left_out=left_out.counts(),
        unchecked_periods=count_unchecked(tables["periods"]),
        unoriented_periods=count_unoriented(tables["periods"]),
    )
    return MatchTables(tables=tables, report=report)


def _periods_table(roster: _Roster, periods: Mapping[int, _Period]) -> pa.Table:
    rows = [
        {
            "game_id": roster.game_id,
            "period_id": p.period_id,
            "start_frame_id": p.start_frame_id,
            "end_frame_id": p.end_frame_id,
            "start_timestamp": 0,
            "end_timestamp": p.end_us - p.zero_us,
            "duration": p.end_us - p.zero_us,
            "home_attacks_right": p.home_attacks_right,
            "direction_source": None,  # set by the keeper anchor
            "team_lists_swapped": False,  # a list swap cannot occur: the provider gives each player by its own id
            "zero_source": p.zero_source,
        }
        for p in periods.values()
    ]
    return pa.Table.from_pylist(rows, schema=PERIODS.schema)


# ------------------------------------------------------------------------------------------------------ the frames


def _tracking_tables(
    admitted: Iterable[_AdmittedFrames],
    roster: _Roster,
    periods: Mapping[int, _Period],
    provider_table: TableSchema,
) -> tuple[pa.Table, pa.Table]:
    """The ``tracking`` and ``tracking_dfl`` rows of each ball and player frame, sorted by period, frame, object."""
    ball_frames: dict[tuple[int, int], tuple[str | None, str | None]] = {}
    sets: list[tuple[str, str, _AdmittedFrames]] = []
    for frames in admitted:
        frameset = frames.frameset
        team = frameset.attributes["TeamId"]  # present: _admit_frames requires it
        is_ball = team.lower() == _BALL
        if is_ball:
            statuses = frameset.frames.get("BallStatus", [None] * frameset.n_frames)
            possessions = frameset.frames.get("BallPossession", [None] * frameset.n_frames)
            for i, frame_id in zip(frames.keep, frames.frame_ids, strict=True):
                status, possession = statuses[i], possessions[i]
                if status is not None and status not in _BALL_STATE:
                    raise DflFileError(
                        _FRAMES_SOURCE, f"Frame {frames.base + i}", "BallStatus", f"{status!r} is not 1 or 0"
                    )
                if possession is not None and possession not in _POSSESSION_GROUND:
                    raise DflFileError(
                        _FRAMES_SOURCE, f"Frame {frames.base + i}", "BallPossession", f"{possession!r} is not 1 or 2"
                    )
                ball_frames[(frames.period_id, frame_id)] = (status, possession)
        person = _BALL if is_ball else frameset.attributes["PersonId"]  # present: _admit_frames requires it
        sets.append((_BALL if is_ball else team, person, frames))

    common: dict[str, list[object]] = {f.name: [] for f in unmarked(TRACKING)}
    provider: dict[str, list[object]] = {f.name: [] for f in provider_table.schema}
    order: list[tuple[int, int, int, int]] = []
    owner_of = {"home": roster.home_team_id, "away": roster.away_team_id}
    for set_index, (team_id, player_id, frames) in enumerate(sets):
        period_id = frames.period_id
        period = periods[period_id]
        columns = frames.frameset.frames
        missing = [None] * frames.frameset.n_frames
        is_ball = player_id == _BALL
        for i, frame_id, t_us in zip(frames.keep, frames.frame_ids, frames.t_us, strict=True):
            status, possession = ball_frames.get((period_id, frame_id), (None, None))
            try:
                x, y = _oriented(
                    _real(columns.get("X", missing)[i]), _real(columns.get("Y", missing)[i]), period.home_attacks_right
                )
                row = {
                    "game_id": roster.game_id,
                    "frame_id": frame_id,
                    "period_id": period_id,
                    "timestamp": t_us - period.zero_us,
                    "ball_state": None if status is None else _BALL_STATE[status],
                    "ball_owning_team_id": None if possession is None else owner_of[_POSSESSION_GROUND[possession]],
                    "team_id": team_id,
                    "player_id": player_id,
                    "x": x,
                    "y": y,
                    "z": _real(columns.get("Z", missing)[i]) if is_ball else None,
                    "ball_owning_player_id": None,
                    "is_detected": None,
                    "confidence": None,
                    "speed": _metres_per_second(columns.get("S", missing)[i]),
                }
                provider_row = {
                    "game_id": roster.game_id,
                    "period_id": period_id,
                    "frame_id": frame_id,
                    "player_id": player_id,
                    "A": _real(columns.get("A", missing)[i]),
                    "D": _real(columns.get("D", missing)[i]),
                    "M": _real(columns.get("M", missing)[i]),
                    "BallPossession": possession if is_ball else None,
                }
            except ValueError as error:
                named = _frame_value_error(frames.frameset, i, f"Frame {frames.base + i}")
                if named is None:
                    raise
                raise named from error
            for name, value in row.items():
                common[name].append(value)
            for name, value in provider_row.items():
                provider[name].append(value)
            order.append((period_id, frame_id, 0 if is_ball else 1, set_index))
    permutation = sorted(range(len(order)), key=order.__getitem__)
    indices = pa.array(permutation, type=pa.int64())
    tracking = pa.table(common, schema=unmarked(TRACKING)).take(indices)
    tracking_dfl = pa.table(provider, schema=provider_table.schema).take(indices)
    return tracking, tracking_dfl


def _officials_tables(
    admitted: Iterable[_AdmittedFrames],
    roster: _Roster,
    periods: Mapping[int, _Period],
    provider_table: TableSchema,
) -> tuple[pa.Table, pa.Table]:
    """The ``officials_tracking`` and ``officials_tracking_dfl`` rows of each referee frame, sorted by period,
    frame and FrameSet."""
    common: dict[str, list[object]] = {f.name: [] for f in OFFICIALS_TRACKING.schema}
    provider: dict[str, list[object]] = {f.name: [] for f in provider_table.schema}
    order: list[tuple[int, int, int]] = []
    for set_index, frames in enumerate(admitted):
        person = frames.frameset.attributes["PersonId"]  # present: _admit_frames requires it
        period = periods[frames.period_id]
        columns = frames.frameset.frames
        missing = [None] * frames.frameset.n_frames
        for i, frame_id, t_us in zip(frames.keep, frames.frame_ids, frames.t_us, strict=True):
            try:
                x, y = _oriented(
                    _real(columns.get("X", missing)[i]), _real(columns.get("Y", missing)[i]), period.home_attacks_right
                )
                speed = _metres_per_second(columns.get("S", missing)[i])
                natives = {name: _real(columns.get(name, missing)[i]) for name in ("A", "D", "M")}
            except ValueError as error:
                named = _frame_value_error(frames.frameset, i, f"Frame {frames.base + i}")
                if named is None:
                    raise
                raise named from error
            key = {"game_id": roster.game_id, "period_id": frames.period_id, "frame_id": frame_id, "person_id": person}
            for name, value in {**key, "timestamp": t_us - period.zero_us, "x": x, "y": y, "speed": speed}.items():
                common[name].append(value)
            for name, value in {**key, **natives}.items():
                provider[name].append(value)
            order.append((frames.period_id, frame_id, set_index))
    indices = pa.array(sorted(range(len(order)), key=order.__getitem__), type=pa.int64())
    officials = pa.table(common, schema=OFFICIALS_TRACKING.schema).take(indices)
    return officials, pa.table(provider, schema=provider_table.schema).take(indices)
