"""The off-pitch mark (ADR-144): one typed fact on every tracking row, set once at ingestion.

Each provider module states its players' coded spans and instants (:class:`PlayerCodes`); this module sets the mark.
A row's mark, in order (ADR-144):

1. A row whose order against a coded instant of its player is uncertain is null: its time lies within
   :data:`TOLERANCE_US` of the instant, in the instant's period. A change at a break (``Instant.banded`` false) makes
   no row null. A code with no frame inside its band makes no row null, so its span is decided.
2. Else, a row inside a coded span takes the span's value, source ``provider_code``.
3. Else, a row at or after an own action of the player, with no coded instant of the player between the action and
   the row, is true, source ``own_action``. Rule 1 comes first, so a row in a band is never made true by rule 3.
4. Else null.

The ball row is null: nobody tests where the ball is. A row of a player with no codes is null.

Point 4: :func:`absent_rows` gives one ``tracking_absent`` row per frame and player whom the codes put on the pitch
(rule 2 true, outside every band) and who has no row in that frame.

A time is a key ``(period_id, timestamp)``, ``timestamp`` in µs on the period clock of the ``tracking`` table.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pyarrow as pa

from silly_kicks.ingest.schema import (
    ON_PITCH_SOURCES,
    TRACKING,
    TRACKING_ABSENT,
    TRACKING_REPEATS,
    TRACKING_UNIDENTIFIED,
    TableSchema,
)

__all__ = [
    "MARK_COLUMNS",
    "OWN_ACTION",
    "PROVIDER_CODE",
    "TOLERANCE_US",
    "Instant",
    "Key",
    "PlayerCodes",
    "Span",
    "absent_rows",
    "codes_from_changes",
    "first_rows",
    "mark_rows",
    "mark_tables",
    "spans_from_changes",
    "unmarked",
    "with_mark",
]

PROVIDER_CODE, OWN_ACTION = ON_PITCH_SOURCES
MARK_COLUMNS = ("on_pitch", "on_pitch_source")
TOLERANCE_US = 1_000_000
"""The band around a coded instant: 1 s, the precision of the instant (not the time a player takes to walk off)."""

# A key orders as (period, value) for a value 0 or more and below 10**13: a time in µs from the period's start (a
# period clock never reaches 10**13 µs, 115 days), or a frame id.
_PERIOD_STRIDE = 10**13

Key = tuple[int, int]
Ints = Sequence[int] | np.ndarray
"""Integer values of the rows: a list or an ``int64`` array."""
Ids = Sequence[str | None] | pa.Array | pa.ChunkedArray
"""The ``player_id`` of the rows: a list, or the Arrow column as it is."""

_SOURCE_NAMES = pa.array([PROVIDER_CODE, OWN_ACTION], type=pa.string())  # by the source code: 0 code, 1 own action


def _key(at: Key) -> int:
    return at[0] * _PERIOD_STRIDE + at[1]


def _keys(period_id: np.ndarray, value: np.ndarray) -> np.ndarray:
    """:func:`_key` for arrays: one ``int64`` that orders ``(period_id, value)``.

    The value is 0 or more and below 10**13: a time in µs from the period's start, or a frame id.
    """
    return period_id * _PERIOD_STRIDE + value


def _ints(column: pa.ChunkedArray) -> np.ndarray:
    """An integer column with no null, as ``int64``."""
    return np.asarray(column.to_numpy(), dtype=np.int64)


def _micros_array(column: pa.ChunkedArray) -> np.ndarray:
    """A time column (``duration[us]``) with no null, as ``int64`` µs."""
    return np.asarray(column.cast(pa.int64()).to_numpy(), dtype=np.int64)


def first_rows(key: np.ndarray) -> np.ndarray:
    """The position of the first row of each distinct key, in key order: one row for each frame, read without a pass
    for each row.

    Args:
        key: One value per row, for example the frame id, or :func:`_keys` of ``(period_id, frame_id)``.
    """
    return np.unique(key, return_index=True)[1]


@dataclass(frozen=True)
class Instant:
    """A coded instant of one player.

    Attributes:
        period_id: The period of the instant.
        timestamp: The instant on the period clock, µs.
        banded: False for a change at a break: no row is in its band.
    """

    period_id: int
    timestamp: int
    banded: bool = True

    @property
    def at(self) -> Key:
        return (self.period_id, self.timestamp)


@dataclass(frozen=True)
class Span:
    """A span that a code decides: ``start`` inclusive, ``end`` exclusive; ``None`` is the start or end of the data."""

    start: Key | None
    end: Key | None
    on_pitch: bool


@dataclass(frozen=True)
class PlayerCodes:
    """One player's codes: the team, the decided spans, the coded instants and the own actions (keys)."""

    team_id: str
    spans: tuple[Span, ...] = ()
    instants: tuple[Instant, ...] = ()
    own_actions: tuple[Key, ...] = ()


def spans_from_changes(starter: bool | None, changes: Sequence[tuple[Instant, bool | None]]) -> tuple[Span, ...]:
    """The decided spans of a player from the lineup value and the ordered changes.

    Before the first change the span takes ``starter`` (a starter true, a substitute false, unknown: no span). From
    each change to the next, the span takes the change's value; ``None`` gives no span there.

    Raises:
        ValueError: if the changes are not in time order.
    """
    spans: list[Span] = []
    start: Key | None = None
    value = starter
    for instant, after in changes:
        if start is not None and _key(instant.at) < _key(start):
            raise ValueError("the changes of a player are not in time order")
        if value is not None:
            spans.append(Span(start=start, end=instant.at, on_pitch=value))
        start, value = instant.at, after
    if value is not None:
        spans.append(Span(start=start, end=None, on_pitch=value))
    return tuple(spans)


def _player_marks(keys: np.ndarray, codes: PlayerCodes, tolerance_us: int) -> tuple[np.ndarray, np.ndarray]:
    """For the keys of one player's rows: the mark (0 false, 1 true, -1 null) and the source (0 code, 1 own action)."""
    mark = np.full(keys.size, -1, dtype=np.int8)
    source = np.zeros(keys.size, dtype=np.int8)
    banded = np.zeros(keys.size, dtype=bool)
    for instant in codes.instants:
        if instant.banded:
            banded |= np.abs(keys - _key(instant.at)) <= tolerance_us
    for span in codes.spans:
        inside = np.ones(keys.size, dtype=bool)
        if span.start is not None:
            inside &= keys >= _key(span.start)
        if span.end is not None:
            inside &= keys < _key(span.end)
        mark[inside & ~banded] = int(span.on_pitch)
    if codes.own_actions:
        actions = np.sort(np.array([_key(a) for a in codes.own_actions], dtype=np.int64))
        instants = np.sort(np.array([_key(i.at) for i in codes.instants], dtype=np.int64))
        last = np.searchsorted(actions, keys, side="right") - 1
        u = actions[np.clip(last, 0, None)]
        # The proof holds from the action up to the player's first coded instant after it.
        nxt = np.searchsorted(instants, u, side="right")
        limit = np.full(keys.size, np.iinfo(np.int64).max, dtype=np.int64)
        within = nxt < instants.size
        limit[within] = instants[nxt[within]]
        proof = (mark == -1) & ~banded & (last >= 0) & (keys < limit)
        mark[proof] = 1
        source[proof] = 1
    return mark, source


def _rows_by_player(player_id: Ids) -> dict[str, np.ndarray]:
    """The row positions of each player, grouped once (no rescan per player); a null player id is in no group."""
    # cast: the Arrow stubs do not narrow the union by isinstance
    if isinstance(player_id, pa.ChunkedArray):
        ids = cast("pa.ChunkedArray", player_id).combine_chunks()
    elif isinstance(player_id, pa.Array):
        ids = cast("pa.Array", player_id)
    else:
        ids = pa.array(player_id, type=pa.string())
    encoded = ids.dictionary_encode()
    codes = encoded.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
    if codes.size == 0:
        return {}
    order = np.argsort(codes, kind="stable")
    ordered = codes[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], ordered.size]
    names = encoded.dictionary.to_pylist()
    return {names[ordered[a]]: order[a:b] for a, b in zip(starts, ends, strict=True) if ordered[a] >= 0}


def mark_rows(
    period_id: Ints,
    timestamp: Ints,
    player_id: Ids,
    codes: Mapping[str, PlayerCodes],
    tolerance_us: int = TOLERANCE_US,
) -> tuple[pa.Array, pa.Array]:
    """The mark (``bool``) and its source (``string``) for each row (the module rule); a row of a player with no codes
    is null in both."""
    keys = _keys(np.asarray(period_id, dtype=np.int64), np.asarray(timestamp, dtype=np.int64))
    rows_of = _rows_by_player(player_id)
    mark = np.full(keys.size, -1, dtype=np.int8)
    source = np.zeros(keys.size, dtype=np.int8)
    for pid, player_codes in codes.items():
        rows = rows_of.get(pid)
        if rows is not None:
            mark[rows], source[rows] = _player_marks(keys[rows], player_codes, tolerance_us)
    null = mark < 0
    marks = pa.array(mark == 1, type=pa.bool_(), mask=null)
    sources = _SOURCE_NAMES.take(pa.array(source, type=pa.int8(), mask=null))  # a null index takes a null
    return marks, sources


def absent_rows(
    game_id: str,
    frames: tuple[Ints, Ints, Ints],
    present: tuple[Ints, Ints, Ids],
    codes: Mapping[str, PlayerCodes],
    tolerance_us: int = TOLERANCE_US,
) -> pa.Table:
    """The ``tracking_absent`` rows: per frame and player whom the codes put on the pitch (rule 2 true, outside every
    band) and who has no row in the frame.

    The rows are in ``(period_id, frame_id, player_id)`` order, ``player_id`` in string order. Two rows with one key
    cannot occur when each frame is given once (each player gives a frame at most one row). A frame given twice gives
    two rows with one key; they are equal in every column, so their order cannot be seen.

    Args:
        game_id: The match.
        frames: ``(period_id, frame_id, timestamp)`` of each frame of ``tracking``, once.
        present: ``(period_id, frame_id, player_id)`` of each row of ``tracking``.
        codes: Each player's codes.
        tolerance_us: The band around a coded instant.
    """
    period, frame, ts = (np.asarray(a, dtype=np.int64) for a in frames)
    keys = _keys(period, ts)
    frame_code = _keys(period, frame)
    row_code = _keys(np.asarray(present[0], dtype=np.int64), np.asarray(present[1], dtype=np.int64))
    rows_of = _rows_by_player(present[2])
    empty = np.empty(0, dtype=np.int64)
    players: list[str] = []
    teams: list[str] = []
    picked: list[np.ndarray] = []
    for pid, player_codes in codes.items():
        decided = PlayerCodes(team_id=player_codes.team_id, spans=player_codes.spans, instants=player_codes.instants)
        mark, _ = _player_marks(keys, decided, tolerance_us)
        on = mark == 1
        if not on.any():
            continue
        missing = on & ~np.isin(frame_code, row_code[rows_of.get(pid, empty)])
        players.append(pid)
        teams.append(player_codes.team_id)
        picked.append(np.flatnonzero(missing))
    idx = np.concatenate(picked) if picked else empty
    who = np.repeat(np.arange(len(players), dtype=np.int64), [a.size for a in picked])
    rank = np.empty(len(players), dtype=np.int64)  # each player's place in player_id order (str order)
    rank[sorted(range(len(players)), key=players.__getitem__)] = np.arange(len(players), dtype=np.int64)
    order = np.lexsort((rank[who], frame[idx], period[idx]))  # stable: the last key sorts first
    idx, who = idx[order], who[order]
    schema = TRACKING_ABSENT.schema
    columns = [
        pa.repeat(pa.scalar(game_id, type=schema.field("game_id").type), idx.size),
        pa.array(period[idx], type=schema.field("period_id").type),
        pa.array(frame[idx], type=schema.field("frame_id").type),
        pa.array(players, type=schema.field("player_id").type).take(pa.array(who, type=pa.int64())),
        pa.array(teams, type=schema.field("team_id").type).take(pa.array(who, type=pa.int64())),
    ]
    return pa.Table.from_arrays(columns, schema=schema)


def _nullable_micros(column: pa.ChunkedArray) -> list[int | None]:
    """A time column (``duration[us]``) that can hold nulls, as integer µs or ``None``."""
    return column.cast(pa.int64()).to_pylist()


def unmarked(declared: TableSchema) -> pa.Schema:
    """The schema of a tracking table without the two mark columns: the schema that an adapter builds first."""
    return pa.schema([f for f in declared.schema if f.name not in MARK_COLUMNS])


def with_mark(
    table: pa.Table, declared: TableSchema, codes: Mapping[str, PlayerCodes], tolerance_us: int = TOLERANCE_US
) -> pa.Table:
    """The table with ``on_pitch`` and ``on_pitch_source`` set by the module rule, in the declared column order.

    A table with no ``player_id`` column (``tracking_unidentified``: no row has a certain player) is null throughout.
    """
    n = table.num_rows
    schema = declared.schema
    if "player_id" in table.column_names:
        marks, sources = mark_rows(
            _ints(table.column("period_id")),
            _micros_array(table.column("timestamp")),
            table.column("player_id"),
            codes,
            tolerance_us,
        )
    else:
        marks, sources = pa.nulls(n, type=pa.bool_()), pa.nulls(n, type=pa.string())
    added = {"on_pitch": marks, "on_pitch_source": sources}
    arrays = [added[f.name].cast(f.type) if f.name in added else table.column(f.name).combine_chunks() for f in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def codes_from_changes(
    lineup: Iterable[tuple[str, str, bool | None]],
    changes: Iterable[tuple[str, Instant, bool | None]],
    own_actions: Iterable[tuple[str, Key]] = (),
) -> dict[str, PlayerCodes]:
    """Each player's codes from the lineup ``(player_id, team_id, is_starter)``, the coded changes
    ``(player_id, instant, value from the instant on)`` and the own actions ``(player_id, key)``.

    A change of a player who is not in the lineup is not read (no team). The changes of one player are taken in time
    order; at one instant, the order of the input holds.
    """
    by_player: dict[str, list[tuple[Instant, bool | None]]] = {}
    for pid, instant, after in changes:
        by_player.setdefault(pid, []).append((instant, after))
    actions: dict[str, list[Key]] = {}
    for pid, at in own_actions:
        actions.setdefault(pid, []).append(at)
    codes: dict[str, PlayerCodes] = {}
    for pid, team_id, starter in lineup:
        ordered = sorted(by_player.get(pid, ()), key=lambda c: _key(c[0].at))
        codes[pid] = PlayerCodes(
            team_id=team_id,
            spans=spans_from_changes(starter, ordered),
            instants=tuple(instant for instant, _ in ordered),
            own_actions=tuple(sorted(actions.get(pid, ()), key=_key)),
        )
    return codes


def mark_tables(
    tables: Mapping[str, pa.Table], game_id: str, codes: Mapping[str, PlayerCodes], tolerance_us: int = TOLERANCE_US
) -> dict[str, pa.Table]:
    """The match's tables with the mark set on ``tracking``, ``tracking_repeats`` and ``tracking_unidentified``
    (each built first with the :func:`unmarked` schema, or empty), and ``tracking_absent`` added."""
    out = dict(tables)
    for declared in (TRACKING, TRACKING_REPEATS, TRACKING_UNIDENTIFIED):
        out[declared.name] = with_mark(tables[declared.name], declared, codes, tolerance_us)
    tracking = out[TRACKING.name]
    period = _ints(tracking.column("period_id"))
    frame = _ints(tracking.column("frame_id"))
    first = first_rows(_keys(period, frame))  # each frame's first row gives the frame's time
    frames = (period[first], frame[first], _micros_array(tracking.column("timestamp"))[first])
    present = (period, frame, tracking.column("player_id"))
    out[TRACKING_ABSENT.name] = absent_rows(game_id, frames, present, codes, tolerance_us)
    return out
