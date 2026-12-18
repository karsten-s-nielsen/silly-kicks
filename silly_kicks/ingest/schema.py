"""One typed format at ingestion: the declared table schemas (ADR-142).

Each column of each table has a kind (:class:`Kind`). The kind gives the column's Arrow type
(:data:`KIND_TYPES`); the source's own type never gives it. One width serves every number: each integer
is ``int64`` and each real is ``float64``.

An id column is ``string``, and its text has one form (:class:`IdForm`): the integer form
``0`` or ``-?[1-9][0-9]*``, the provider's own text, or a built form. A column that more than one provider
fills (``game_id``, ``team_id``, ...) declares :attr:`IdForm.BY_PROVIDER`; :data:`PROVIDER_ID_FORMS` then
gives the form for each provider.

The schema of each table is a :class:`TableSchema`: one ``pyarrow.Schema`` with each field's kind in the
field metadata (``kind``, and ``id_form``, ``domain``, ``sentinel`` where they apply), and the table's key.
:func:`assert_schema`, :func:`assert_domain` and :func:`assert_key` check a table against it.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import pyarrow as pa

__all__ = [
    "EVENTS",
    "ID_FORM_PATTERNS",
    "KIND_TYPES",
    "LEFT_OUT",
    "LEFT_OUT_REASONS",
    "METADATA",
    "OFFICIALS_TRACKING",
    "ON_PITCH_SOURCES",
    "PERIODS",
    "PERIOD_IDS",
    "PERSONS",
    "PERSON_KINDS",
    "PLAYERS",
    "PROVIDERS",
    "PROVIDER_ID_FORMS",
    "SCHEMA_VERSION",
    "TEAMS",
    "TRACKING",
    "TRACKING_ABSENT",
    "TRACKING_REPEATS",
    "TRACKING_UNIDENTIFIED",
    "DomainError",
    "DuplicateKeyError",
    "IdForm",
    "Kind",
    "SchemaMismatchError",
    "TableSchema",
    "assert_domain",
    "assert_key",
    "assert_schema",
    "column",
    "common_tables",
    "declared_schemas",
    "field_domain",
    "field_id_form",
    "field_kind",
    "field_sentinel",
    "register_provider_table",
]

SCHEMA_VERSION = "1"
"""The version of the declared format. ``metadata.schema_version`` holds it."""


class Kind(str, Enum):
    """The kind of a value. Each kind has one Arrow type (:data:`KIND_TYPES`).

    Examples:
        >>> Kind("frame"), str(KIND_TYPES[Kind.FRAME]), str(KIND_TYPES[Kind.TIME])
        (<Kind.FRAME: 'frame'>, 'int64', 'duration[us]')
    """

    ID = "id"
    CODE = "code"
    TEXT = "text"
    FLAG = "flag"
    COUNT = "count"
    FRAME = "frame"
    PERIOD = "period"
    REAL = "real"
    TIME = "time"
    INSTANT = "instant"
    DATE_TIME_NO_ZONE = "date_time_no_zone"
    DATE = "date"


KIND_TYPES: Mapping[Kind, pa.DataType] = MappingProxyType(
    {
        Kind.ID: pa.string(),
        Kind.CODE: pa.string(),
        Kind.TEXT: pa.string(),
        Kind.FLAG: pa.bool_(),
        Kind.COUNT: pa.int64(),
        Kind.FRAME: pa.int64(),
        Kind.PERIOD: pa.int64(),
        Kind.REAL: pa.float64(),
        Kind.TIME: pa.duration("us"),
        Kind.INSTANT: pa.timestamp("us", tz="UTC"),
        Kind.DATE_TIME_NO_ZONE: pa.timestamp("us"),
        Kind.DATE: pa.date32(),
    }
)
"""The one Arrow type of each kind. A list column has the list type of its kind's type."""


class IdForm(str, Enum):
    """The text form of an id column.

    Examples:
        >>> integer = ID_FORM_PATTERNS[IdForm.INTEGER]
        >>> bool(integer.fullmatch("1")), bool(integer.fullmatch("1.0"))
        (True, False)
    """

    INTEGER = "integer"
    """The decimal text of an integer: no sign for zero, no leading zero, no point, no exponent."""
    TEXT = "text"
    """The provider's own text; never a number in a spelling other than the integer form."""
    GS_EVENT = "gs_event"
    """The Gradient Sports event id ``<gameEventId>:<possessionEventId>``, or ``<gameEventId>:``."""
    BY_PROVIDER = "by_provider"
    """A column that more than one provider fills: :data:`PROVIDER_ID_FORMS` gives the form."""


_INTEGER_TEXT = r"(?:0|-?[1-9][0-9]*)"

ID_FORM_PATTERNS: Mapping[IdForm, re.Pattern[str]] = MappingProxyType(
    {
        IdForm.INTEGER: re.compile(_INTEGER_TEXT),
        IdForm.GS_EVENT: re.compile(rf"{_INTEGER_TEXT}:(?:{_INTEGER_TEXT})?"),
    }
)
"""The full-match pattern of each built or integer id form. :attr:`IdForm.TEXT` has no pattern."""

PROVIDERS: frozenset[str] = frozenset({"dfl", "gradientsports", "opta", "skillcorner", "statsbomb", "wyscout"})
"""The supported providers (``metadata.provider``). Metrica is outside the supported set."""

PERIOD_IDS: tuple[int, ...] = (1, 2, 3, 4, 5)
"""The period code domain: 1 and 2 the halves, 3 and 4 the extra-time halves, 5 the shoot-out."""

LEFT_OUT_REASONS: frozenset[str] = frozenset(
    {
        "no_period",
        "no_time",
        "period_outside_domain",
        "id_not_integer",
        "type_outside_domain",
        "undeclared_field",
        "undeclared_qualifier",
        "key_held_twice",
        "no_key",
        "value_not_of_kind",
        "reference_not_held",
        "direction_not_known",
    }
)
"""The reasons for which a record goes to ``left_out``.

``undeclared_field``, ``undeclared_qualifier``, ``value_not_of_kind`` and ``direction_not_known`` (StatsBomb: a 360
frame whose actor fits no event of its moment) keep the record's row too: the row holds
each declared field that reads, and ``left_out`` holds the whole record. Each other reason takes the record's row
away. ``key_held_twice`` is a record
whose key another record of the same match holds, in a table that has no copy index: the first record in file order
keeps the row. ``no_key`` is a record with no value for a key column of its table (StatsBomb: a manager or a
referee object with a null id and another field given); it has no row. ``value_not_of_kind`` is a record with a
declared field whose value does not read as its kind, where a rule of the adapter names it (StatsBomb: a 360
``visible_area`` that is not a list of number pairs); elsewhere such a value is a damaged file. ``reference_not_held``
is a record that names a row that the tables of the match do not hold (StatsBomb: a 360 frame of an event with no
row); it has no row.
"""

_META_KIND = b"kind"
_META_ID_FORM = b"id_form"
_META_DOMAIN = b"domain"
_META_SENTINEL = b"sentinel"


class SchemaMismatchError(ValueError):
    """A table's schema is not its declared schema, or a column declared not null holds a null.

    Examples:
        >>> import pyarrow as pa
        >>> try:
        ...     assert_schema(pa.table({"game_id": ["1"]}), TEAMS)
        ... except SchemaMismatchError as error:
        ...     print("refused")
        refused
    """


class DomainError(ValueError):
    """A coded column holds a value outside its domain.

    Examples:
        >>> import pyarrow as pa
        >>> row = {"game_id": "g", "team_id": "t", "name": "n", "ground": "neutral"}
        >>> try:
        ...     assert_domain(pa.Table.from_pylist([row], schema=TEAMS.schema), TEAMS)
        ... except DomainError:
        ...     print("refused")
        refused
    """


class DuplicateKeyError(ValueError):
    """A table's key is not unique.

    Examples:
        >>> import pyarrow as pa
        >>> row = {"game_id": "g", "team_id": "t", "name": "n", "ground": "home"}
        >>> try:
        ...     assert_key(pa.Table.from_pylist([row, row], schema=TEAMS.schema), TEAMS)
        ... except DuplicateKeyError:
        ...     print("refused")
        refused
    """


def column(
    name: str,
    kind: Kind,
    *,
    nullable: bool,
    id_form: IdForm | None = None,
    domain: Iterable[str | int] | None = None,
    sentinel: str | None = None,
    is_list: bool = False,
) -> pa.Field:
    """Declare one column: its Arrow type comes from its kind.

    Args:
        name: The column name.
        kind: The kind of the column's values.
        nullable: Whether the column can hold a null.
        id_form: The text form; required for an id column, refused for any other kind.
        domain: The closed set of values of a code or period column; ``None`` where the domain is the provider's.
        sentinel: One text that an id column holds outside its form (``"ball"`` on the tracking ball row).
        is_list: The column holds a list of values of its kind.

    Returns:
        The ``pyarrow.Field`` with the kind and its details in the field metadata.

    Examples:
        >>> field = column("frame_id", Kind.FRAME, nullable=False)
        >>> str(field.type), field.nullable, field_kind(field)
        ('int64', False, <Kind.FRAME: 'frame'>)
    """
    if (kind is Kind.ID) != (id_form is not None):
        raise ValueError(f"{name}: an id column, and only an id column, declares an id form")
    if sentinel is not None and kind is not Kind.ID:
        raise ValueError(f"{name}: only an id column declares a sentinel")
    if domain is not None and kind not in (Kind.CODE, Kind.PERIOD):
        raise ValueError(f"{name}: only a code or period column declares a domain")
    arrow_type = KIND_TYPES[kind]
    if is_list:
        arrow_type = pa.list_(arrow_type)
    metadata: dict[bytes, bytes] = {_META_KIND: kind.value.encode()}
    if id_form is not None:
        metadata[_META_ID_FORM] = id_form.value.encode()
    if domain is not None:
        metadata[_META_DOMAIN] = json.dumps(sorted(domain)).encode()
    if sentinel is not None:
        metadata[_META_SENTINEL] = sentinel.encode()
    return pa.field(name, arrow_type, nullable=nullable, metadata=metadata)


def field_kind(field: pa.Field) -> Kind | None:
    """Return the declared kind of a field, or ``None`` where it declares none.

    Examples:
        >>> field_kind(TRACKING.schema.field("x"))
        <Kind.REAL: 'real'>
    """
    raw = (field.metadata or {}).get(_META_KIND)
    return None if raw is None else Kind(raw.decode())


def field_id_form(field: pa.Field) -> IdForm | None:
    """Return the declared id form of a field, or ``None`` where it declares none.

    Examples:
        >>> field_id_form(EVENTS.schema.field("event_id")), field_id_form(EVENTS.schema.field("x"))
        (<IdForm.BY_PROVIDER: 'by_provider'>, None)
    """
    raw = (field.metadata or {}).get(_META_ID_FORM)
    return None if raw is None else IdForm(raw.decode())


def field_domain(field: pa.Field) -> frozenset[str | int] | None:
    """Return the declared domain of a field, or ``None`` where it declares none.

    Examples:
        >>> sorted(field_domain(TEAMS.schema.field("ground")))
        ['away', 'home']
    """
    raw = (field.metadata or {}).get(_META_DOMAIN)
    return None if raw is None else frozenset(json.loads(raw.decode()))


def field_sentinel(field: pa.Field) -> str | None:
    """Return the declared sentinel of an id field, or ``None`` where it declares none.

    Examples:
        >>> field_sentinel(TRACKING.schema.field("player_id"))
        'ball'
    """
    raw = (field.metadata or {}).get(_META_SENTINEL)
    return None if raw is None else raw.decode()


@dataclass(frozen=True)
class TableSchema:
    """One declared table: its name, its ``pyarrow.Schema`` and its key.

    Examples:
        >>> import pyarrow as pa
        >>> table = TableSchema("t", pa.schema([column("n", Kind.COUNT, nullable=False)]), ("n",))
        >>> table.key, table.schema.names
        (('n',), ['n'])
    """

    name: str
    schema: pa.Schema
    key: tuple[str, ...]

    def __post_init__(self) -> None:
        names = self.schema.names
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: a column name occurs twice")
        missing = [k for k in self.key if k not in names]
        if missing:
            raise ValueError(f"{self.name}: key columns {missing} are not declared")
        nullable_keys = [k for k in self.key if self.schema.field(k).nullable]
        if nullable_keys:
            raise ValueError(f"{self.name}: key columns {nullable_keys} are declared nullable")


def _table(name: str, key: tuple[str, ...], fields: Iterable[pa.Field]) -> TableSchema:
    return TableSchema(name=name, schema=pa.schema(list(fields)), key=key)


_BY = IdForm.BY_PROVIDER

ON_PITCH_SOURCES = ("provider_code", "own_action")
"""The domain of ``on_pitch_source``: why a row is on the pitch or off it (null exactly where ``on_pitch`` is null)."""

_TRACKING_FIELDS: tuple[pa.Field, ...] = (
    column("game_id", Kind.ID, nullable=False, id_form=_BY),
    column("frame_id", Kind.FRAME, nullable=False),
    column("period_id", Kind.PERIOD, nullable=False, domain=PERIOD_IDS),
    column("timestamp", Kind.TIME, nullable=False),
    column("ball_state", Kind.CODE, nullable=True, domain=("alive", "dead")),
    column("ball_owning_team_id", Kind.ID, nullable=True, id_form=_BY),
    column("team_id", Kind.ID, nullable=False, id_form=_BY, sentinel="ball"),
    column("player_id", Kind.ID, nullable=False, id_form=_BY, sentinel="ball"),
    column("x", Kind.REAL, nullable=True),
    column("y", Kind.REAL, nullable=True),
    column("z", Kind.REAL, nullable=True),
    column("ball_owning_player_id", Kind.ID, nullable=True, id_form=_BY),
    column("is_detected", Kind.FLAG, nullable=True),
    column("confidence", Kind.CODE, nullable=True, domain=("low", "medium", "high")),
    column("speed", Kind.REAL, nullable=True),
    # The off-pitch mark (ADR-144): set once at ingestion by silly_kicks.ingest._on_pitch.
    column("on_pitch", Kind.FLAG, nullable=True),
    column("on_pitch_source", Kind.CODE, nullable=True, domain=ON_PITCH_SOURCES),
)
_TRACKING_KEY = ("game_id", "period_id", "frame_id", "player_id")

TRACKING = _table("tracking", _TRACKING_KEY, _TRACKING_FIELDS)
"""Their tracking table, long layout: one row per object per frame; the ball is a row (``"ball"`` ids). ``speed`` is
in metres per second for each provider.

``on_pitch`` is the off-pitch mark (ADR-144): true, false or null on each player row, from the provider's codes
and times, then from a player's own action as proof that the player is back. A false row stays in the table, and no
function counts it as a player. A null row is a row whose state the codes do not decide; a result that needs to know
who is on the pitch in its frame is missing. The ball row's mark is null: nobody tests where the ball is.
``on_pitch_source`` is ``provider_code`` or ``own_action``, and null exactly where ``on_pitch`` is null."""

TRACKING_ABSENT = _table(
    "tracking_absent",
    _TRACKING_KEY,
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("period_id", Kind.PERIOD, nullable=False, domain=PERIOD_IDS),
        column("frame_id", Kind.FRAME, nullable=False),
        column("player_id", Kind.ID, nullable=False, id_form=_BY),
        column("team_id", Kind.ID, nullable=False, id_form=_BY),
    ),
)
"""A player whom the codes put on the pitch in a frame of ``tracking`` and who has no row in that frame (point 4 of
ADR-144). The format writes no row for the player in ``tracking``. Contract for a reader of the format: it adds
each absent player to the frame as a row with no position and ``on_pitch`` true, so a result that needs the frame's
players is missing for that frame."""

TRACKING_REPEATS = _table(
    "tracking_repeats",
    (*_TRACKING_KEY, "copy_index"),
    (*_TRACKING_FIELDS, column("copy_index", Kind.COUNT, nullable=False)),
)
"""A repeated frame record after its first copy (the first copy is in ``tracking``)."""

TRACKING_UNIDENTIFIED = _table(
    "tracking_unidentified",
    ("game_id", "period_id", "frame_id", "copy_index", "team_id", "label_in_frame"),
    (
        *(
            column("team_id", Kind.ID, nullable=False, id_form=_BY) if f.name == "team_id" else f
            for f in _TRACKING_FIELDS
            if f.name != "player_id"
        ),
        column("label_in_frame", Kind.COUNT, nullable=False),
        column("copy_index", Kind.COUNT, nullable=False),
    ),
)
"""A player row with no certain player: the positions of a period whose team lists the provider gives swapped (GS
only; ``periods.team_lists_swapped``). Each row is under its right team; ``label_in_frame`` is the provider's shirt
label as given. A label names one item in one frame: it is no player and no track (in the swapped periods of the held
files a label jumps 2.3 to 5.7 times in 1,000 frame steps, against 0.1 to 2.1 in the other periods). ``copy_index`` is
0 for the first copy of a frame record and 1, 2, ... for its repeats (as ``tracking_repeats``). The period's ball rows
stay in ``tracking``. No rows for DFL, SkillCorner and StatsBomb: they give each player by its own id."""

OFFICIALS_TRACKING = _table(
    "officials_tracking",
    ("game_id", "period_id", "frame_id", "person_id"),
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("frame_id", Kind.FRAME, nullable=False),
        column("period_id", Kind.PERIOD, nullable=False, domain=PERIOD_IDS),
        column("timestamp", Kind.TIME, nullable=False),
        column("person_id", Kind.ID, nullable=False, id_form=_BY),
        column("x", Kind.REAL, nullable=True),
        column("y", Kind.REAL, nullable=True),
        column("speed", Kind.REAL, nullable=True),
    ),
)
"""The match officials' positions, long layout: one row per official per frame, in the frame of ``tracking`` (CDF
metres, the home team attacks to positive x). ``speed`` is in metres per second. ``person_id`` is a ``persons`` id."""

PERSON_KINDS = ("coach", "team_official", "referee")
"""The kinds of a person who is not a player: one term per kind for each provider (the DFL ``Trainer`` and the
SkillCorner coach are a ``coach``)."""

PERSONS = _table(
    "persons",
    ("game_id", "person_kind", "person_id"),
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("person_id", Kind.ID, nullable=False, id_form=_BY),
        column("person_kind", Kind.CODE, nullable=False, domain=frozenset(PERSON_KINDS)),
        column("team_id", Kind.ID, nullable=True, id_form=_BY),
        column("role", Kind.TEXT, nullable=True),
        column("first_name", Kind.TEXT, nullable=True),
        column("last_name", Kind.TEXT, nullable=True),
        column("short_name", Kind.TEXT, nullable=True),
    ),
)
"""One row per person of a match who is not a player (coach, team official, referee); a player is a row of
``players``. ``team_id`` is null for a referee. ``role`` is the provider's own text.

The key holds ``person_kind``: a provider's person id is unique within its id space only, and StatsBomb numbers its
managers and its referees in two spaces (held: 9 matches where a manager and the referee share a number)."""

METADATA = _table(
    "metadata",
    ("game_id",),
    (
        column("provider", Kind.CODE, nullable=False, domain=PROVIDERS),
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("game_date", Kind.DATE, nullable=True),
        column("home_team", Kind.TEXT, nullable=False),
        column("home_team_id", Kind.ID, nullable=False, id_form=_BY),
        column("away_team", Kind.TEXT, nullable=False),
        column("away_team_id", Kind.ID, nullable=False, id_form=_BY),
        column("pitch_length", Kind.REAL, nullable=False),
        column("pitch_width", Kind.REAL, nullable=False),
        column("fps", Kind.REAL, nullable=True),
        column("version", Kind.TEXT, nullable=True),
        column("coordinate_system", Kind.CODE, nullable=False, domain=("cdf",)),
        column("orientation", Kind.CODE, nullable=False, domain=("static_home_away",)),
        column("pitch_size_source", Kind.CODE, nullable=False, domain=("provider", "assumed")),
        column("z_source", Kind.CODE, nullable=False, domain=("measured", "estimated", "absent")),
        column("speed_source", Kind.CODE, nullable=False, domain=("native", "absent")),
        column("schema_version", Kind.CODE, nullable=False, domain=(SCHEMA_VERSION,)),
        column("source_file_id", Kind.ID, nullable=True, id_form=_BY),
    ),
)
"""One row per match: their 13 columns and 5 added columns."""

TEAMS = _table(
    "teams",
    ("game_id", "team_id"),
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("team_id", Kind.ID, nullable=False, id_form=_BY),
        column("name", Kind.TEXT, nullable=False),
        column("ground", Kind.CODE, nullable=False, domain=("home", "away")),
    ),
)
"""One row per team per match."""

PLAYERS = _table(
    "players",
    ("game_id", "player_id"),
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("team_id", Kind.ID, nullable=False, id_form=_BY),
        column("player_id", Kind.ID, nullable=False, id_form=_BY),
        column("name", Kind.TEXT, nullable=True),
        column("nickname", Kind.TEXT, nullable=True),
        column("first_name", Kind.TEXT, nullable=True),
        column("last_name", Kind.TEXT, nullable=True),
        column("jersey_number", Kind.COUNT, nullable=True),
        column("position", Kind.TEXT, nullable=True),
        column("is_starter", Kind.FLAG, nullable=True),
        column("minutes_played", Kind.REAL, nullable=True),
        column("minutes_ball_in_play", Kind.REAL, nullable=True),
        column("minutes_in_possession", Kind.REAL, nullable=True),
        column("minutes_out_possession", Kind.REAL, nullable=True),
        column("is_goalkeeper", Kind.FLAG, nullable=False),
        column("is_goalkeeper_source", Kind.CODE, nullable=False, domain=frozenset({"native", "derived"})),
    ),
)
"""One row per player per match: their 14 columns and 2 added columns. Ingestion fills no ``minutes_*``."""

PERIODS = _table(
    "periods",
    ("game_id", "period_id"),
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("period_id", Kind.PERIOD, nullable=False, domain=PERIOD_IDS),
        column("start_frame_id", Kind.FRAME, nullable=True),
        column("end_frame_id", Kind.FRAME, nullable=True),
        column("start_timestamp", Kind.TIME, nullable=False),
        column("end_timestamp", Kind.TIME, nullable=False),
        column("duration", Kind.TIME, nullable=False),
        column("home_attacks_right", Kind.FLAG, nullable=True),
        column(
            "direction_source",
            Kind.CODE,
            nullable=True,
            domain=("provider", "keeper_anchor", "provider_unchecked", "keeper_only"),
        ),
        column("team_lists_swapped", Kind.FLAG, nullable=True),
        column(
            "zero_source",
            Kind.CODE,
            nullable=False,
            domain=("first_frame", "kickoff", "first_event", "period_clock", "match_clock"),
        ),
    ),
)
"""One row per period per match: their 7 columns and 4 added columns. ``direction_source`` states the source of
``home_attacks_right`` (:mod:`silly_kicks.ingest._anchor`): ``provider`` (checked by a keeper, and the check agrees),
``keeper_anchor`` (corrected by the keeper anchor of ADR-035), ``provider_unchecked`` (no keeper checked it) or
``keeper_only`` (no provider direction: the keepers alone gave it, the owner's decision of 2026-12-12); null where the
period has no direction (no provider direction and nothing to check: its positions are null).
``team_lists_swapped`` is true where the provider's two team lists were found swapped in the period and were put back
under the right teams (GS only, the owner's decision of 2026-12-13); false where the GS test
found them not swapped, and for each provider that gives a player by an id of its own; null where the GS test did
not decide (no events file, fewer than 30 votes): the player ids of that period are not checked. ``zero_source`` states
the time of the period's zero: the first frame (``first_frame``), the kickoff event (``kickoff``), the first event
record of a period with no kickoff, the shoot-out (``first_event``), the provider's period clock (``period_clock``)
or the nominal start of the period on the match clock (``match_clock``)."""

EVENTS = _table(
    "events",
    ("game_id", "event_id", "copy_index"),
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("event_id", Kind.ID, nullable=False, id_form=_BY),
        column("copy_index", Kind.COUNT, nullable=False),
        column("sequence", Kind.COUNT, nullable=False),
        column("period_id", Kind.PERIOD, nullable=False, domain=PERIOD_IDS),
        column("timestamp", Kind.TIME, nullable=False),
        column("team_id", Kind.ID, nullable=True, id_form=_BY),
        column("player_id", Kind.ID, nullable=True, id_form=_BY),
        column("type", Kind.CODE, nullable=False),
        column("x", Kind.REAL, nullable=True),
        column("y", Kind.REAL, nullable=True),
        column("end_x", Kind.REAL, nullable=True),
        column("end_y", Kind.REAL, nullable=True),
        column("frame_id", Kind.FRAME, nullable=True),
    ),
)
"""One row per provider event record. ``type`` holds the provider's own code; its domain is the provider's."""

LEFT_OUT = _table(
    "left_out",
    ("game_id", "source", "record_index"),
    (
        column("game_id", Kind.ID, nullable=False, id_form=_BY),
        column("source", Kind.TEXT, nullable=False),
        column("reason", Kind.CODE, nullable=False, domain=LEFT_OUT_REASONS),
        column("record_index", Kind.COUNT, nullable=False),
        column("record", Kind.TEXT, nullable=False),
    ),
)
"""A record kept whole as JSON text, with its reason.

It is a record with no row, or the record of a row that holds undeclared content.
"""

_COMMON: tuple[TableSchema, ...] = (
    TRACKING,
    TRACKING_ABSENT,
    TRACKING_REPEATS,
    TRACKING_UNIDENTIFIED,
    OFFICIALS_TRACKING,
    PERSONS,
    METADATA,
    TEAMS,
    PLAYERS,
    PERIODS,
    EVENTS,
    LEFT_OUT,
)

PROVIDER_ID_FORMS: Mapping[str, Mapping[str, IdForm]] = MappingProxyType(
    {
        "dfl": MappingProxyType(
            {
                # DFL object ids (``DFL-MAT-...``, ``DFL-CLU-...``, ``DFL-OBJ-...``) are text by nature; the event
                # id ``EventId`` is integer text; ``source_file_id`` is the delivered file's ``RequestId``.
                "game_id": IdForm.TEXT,
                "event_id": IdForm.INTEGER,
                "team_id": IdForm.TEXT,
                "player_id": IdForm.TEXT,
                "person_id": IdForm.TEXT,
                "home_team_id": IdForm.TEXT,
                "away_team_id": IdForm.TEXT,
                "ball_owning_team_id": IdForm.TEXT,
                "ball_owning_player_id": IdForm.TEXT,
                "source_file_id": IdForm.TEXT,
            }
        ),
        "gradientsports": MappingProxyType(
            {
                # GS ids are numbers (JSON integers, whole floats or integer text): each in the integer form.
                "game_id": IdForm.INTEGER,
                "event_id": IdForm.GS_EVENT,
                "team_id": IdForm.INTEGER,
                "player_id": IdForm.INTEGER,
                "person_id": IdForm.INTEGER,
                "home_team_id": IdForm.INTEGER,
                "away_team_id": IdForm.INTEGER,
                "ball_owning_team_id": IdForm.INTEGER,
                "ball_owning_player_id": IdForm.INTEGER,
                "source_file_id": IdForm.INTEGER,
            }
        ),
        "skillcorner": MappingProxyType(
            {
                # SkillCorner match, team, player and person ids are numbers (JSON or Arrow integers): the integer
                # form. Its event ids (``8_0``) are the provider's own text.
                "game_id": IdForm.INTEGER,
                "event_id": IdForm.TEXT,
                "team_id": IdForm.INTEGER,
                "player_id": IdForm.INTEGER,
                "person_id": IdForm.INTEGER,
                "home_team_id": IdForm.INTEGER,
                "away_team_id": IdForm.INTEGER,
                "ball_owning_team_id": IdForm.INTEGER,
                "ball_owning_player_id": IdForm.INTEGER,
                "source_file_id": IdForm.INTEGER,
            }
        ),
        "statsbomb": MappingProxyType(
            {
                # StatsBomb match, team, player and person ids are JSON integers: the integer form. Its event ids are
                # its own text (UUIDs).
                "game_id": IdForm.INTEGER,
                "event_id": IdForm.TEXT,
                "team_id": IdForm.INTEGER,
                "player_id": IdForm.INTEGER,
                "person_id": IdForm.INTEGER,
                "home_team_id": IdForm.INTEGER,
                "away_team_id": IdForm.INTEGER,
                "ball_owning_team_id": IdForm.INTEGER,
                "ball_owning_player_id": IdForm.INTEGER,
                "source_file_id": IdForm.INTEGER,
            }
        ),
        "wyscout": MappingProxyType(
            {
                # Wyscout v2 match, event, team, player and person ids are JSON integers (some area ids are integer
                # text): each in the integer form.
                "game_id": IdForm.INTEGER,
                "event_id": IdForm.INTEGER,
                "team_id": IdForm.INTEGER,
                "player_id": IdForm.INTEGER,
                "person_id": IdForm.INTEGER,
                "home_team_id": IdForm.INTEGER,
                "away_team_id": IdForm.INTEGER,
                "ball_owning_team_id": IdForm.INTEGER,
                "ball_owning_player_id": IdForm.INTEGER,
                "source_file_id": IdForm.INTEGER,
            }
        ),
    }
)
"""The id form of each :attr:`IdForm.BY_PROVIDER` column, per provider, keyed by column name."""

_PROVIDER_TABLES: dict[str, TableSchema] = {}


def register_provider_table(table: TableSchema) -> TableSchema:
    """Add a provider table to the declared schemas and return it.

    Each provider module declares its typed provider tables (``events_dfl``, ``tracking_dfl``, ...) through this
    call, so :func:`declared_schemas` gives every table of the cycle.

    Examples:
        >>> import pyarrow as pa
        >>> try:
        ...     register_provider_table(TableSchema("events", pa.schema([]), ()))
        ... except ValueError as error:
        ...     print(error)
        table events is declared twice
    """
    if table.name in _PROVIDER_TABLES or any(t.name == table.name for t in _COMMON):
        raise ValueError(f"table {table.name} is declared twice")
    _PROVIDER_TABLES[table.name] = table
    return table


def common_tables() -> tuple[TableSchema, ...]:
    """Return the common tables (events and tracking, and the tables beside them).

    Examples:
        >>> [table.name for table in common_tables()][:3]
        ['tracking', 'tracking_absent', 'tracking_repeats']
    """
    return _COMMON


def _provider_packages() -> tuple[str, ...]:
    """The provider packages of ``silly_kicks.ingest``: each sub-package, found on disk (none is named here)."""
    import silly_kicks.ingest as ingest

    return tuple(
        sorted(info.name for info in pkgutil.iter_modules(ingest.__path__, f"{ingest.__name__}.") if info.ispkg)
    )


def declared_schemas() -> tuple[TableSchema, ...]:
    """Return every declared table: the common tables and each provider table.

    Each provider package of ``silly_kicks.ingest`` declares its tables when it is imported; this imports each one
    that is on disk, so no provider table can miss the checks that read this list.

    Examples:
        >>> {"events", "events_dfl", "tracking_dfl"} <= {table.name for table in declared_schemas()}
        True
    """
    for module in _provider_packages():
        importlib.import_module(module)
    return (*_COMMON, *_PROVIDER_TABLES.values())


def _describe(field: pa.Field) -> str:
    meta = dict(field.metadata or {})
    shown = {k.decode(): v.decode() for k, v in sorted(meta.items())}
    return f"{field.name}: {field.type}, nullable={field.nullable}, {shown}"


def assert_schema(table: pa.Table, declared: TableSchema) -> None:
    """Check that a table has its declared schema exactly.

    The check compares the column names in order, each type, each nullability and each field's metadata
    (kind, id form, domain, sentinel). It then checks that no column declared not null holds a null.

    Raises:
        SchemaMismatchError: on the first difference, with both sides named.

    Examples:
        >>> assert_schema(TEAMS.schema.empty_table(), TEAMS)  # passes: nothing to report
    """
    got = table.schema
    want = declared.schema
    if got.names != want.names:
        raise SchemaMismatchError(f"{declared.name}: columns {got.names} are not the declared {want.names}")
    for got_field, want_field in zip(got, want, strict=True):
        if not got_field.equals(want_field, check_metadata=True):
            raise SchemaMismatchError(
                f"{declared.name}: column {_describe(got_field)} is not the declared {_describe(want_field)}"
            )
    for want_field in want:
        if not want_field.nullable:
            nulls = table.column(want_field.name).null_count
            if nulls:
                raise SchemaMismatchError(
                    f"{declared.name}: column {want_field.name} is declared not null and holds {nulls} nulls"
                )


def assert_domain(
    table: pa.Table,
    declared: TableSchema,
    domains: Mapping[str, Iterable[str | int]] | None = None,
) -> None:
    """Check that each coded column holds only values of its domain.

    Args:
        table: The table to check.
        declared: Its declared schema; each field's declared domain applies.
        domains: The provider's domains of the columns whose domain is the provider's (``events.type``), by
            column name. Only a column with no declared domain takes one here: a declared domain is never replaced.
            A column with no declared domain and no entry here is not checked.

    Raises:
        DomainError: for the first column that holds a value outside its domain, with up to 10 such values.
        ValueError: for a domain given for a column that the table does not have, or that has a declared domain.

    Examples:
        >>> import pyarrow as pa
        >>> row = {"game_id": "g", "team_id": "t", "name": "n", "ground": "home"}
        >>> assert_domain(pa.Table.from_pylist([row], schema=TEAMS.schema), TEAMS)  # passes
    """
    extra = {name: frozenset(values) for name, values in (domains or {}).items()}
    for name in extra:
        if name not in declared.schema.names:
            raise ValueError(f"{declared.name}: no column {name} for the domain given")
        if field_domain(declared.schema.field(name)) is not None:
            raise ValueError(f"{declared.name}: column {name} has a declared domain; a given domain cannot replace it")
    for field in declared.schema:
        domain = extra.get(field.name, field_domain(field))
        if domain is None:
            continue
        present = table.column(field.name).drop_null().unique().to_pylist()
        outside = sorted((v for v in present if v not in domain), key=str)
        if outside:
            raise DomainError(f"{declared.name}: column {field.name} holds values outside its domain: {outside[:10]}")


def assert_key(table: pa.Table, declared: TableSchema) -> None:
    """Check that the table's key is unique.

    Raises:
        DuplicateKeyError: with the number of key values that occur more than once.

    Examples:
        >>> import pyarrow as pa
        >>> rows = [{"game_id": "g", "team_id": t, "name": "n", "ground": "home"} for t in ("a", "b")]
        >>> assert_key(pa.Table.from_pylist(rows, schema=TEAMS.schema), TEAMS)  # passes
    """
    key = list(declared.key)
    counts = table.select(key).group_by(key).aggregate([([], "count_all")])
    repeated = int((counts.column("count_all").to_numpy() > 1).sum())
    if repeated:
        raise DuplicateKeyError(f"{declared.name}: {repeated} key values of {key} occur more than once")
