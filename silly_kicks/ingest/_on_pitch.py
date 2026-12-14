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

_PERIOD_STRIDE = 10**13  # µs; a period clock never reaches 10**13 µs (115 days), so a key orders as (period, time)

Key = tuple[int, int]


def _key(at: Key) -> int:
    return at[0] * _PERIOD_STRIDE + at[1]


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


def _rows_by_player(player_id: Sequence[str | None]) -> dict[str, np.ndarray]:
    """The row positions of each player, grouped once (no rescan per player); a null player id is in no group."""
    encoded = pa.array(player_id, type=pa.string()).dictionary_encode()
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
    period_id: Sequence[int],
    timestamp: Sequence[int],
    player_id: Sequence[str],
    codes: Mapping[str, PlayerCodes],
    tolerance_us: int = TOLERANCE_US,
) -> tuple[list[bool | None], list[str | None]]:
    """The mark and its source for each row (the module rule); a row of a player with no codes is null."""
    keys = np.asarray(period_id, dtype=np.int64) * _PERIOD_STRIDE + np.asarray(timestamp, dtype=np.int64)
    rows_of = _rows_by_player(player_id)
    mark = np.full(keys.size, -1, dtype=np.int8)
    source = np.zeros(keys.size, dtype=np.int8)
    for pid, player_codes in codes.items():
        rows = rows_of.get(pid)
        if rows is not None:
            mark[rows], source[rows] = _player_marks(keys[rows], player_codes, tolerance_us)
    marks: list[bool | None] = [None if m < 0 else bool(m) for m in mark.tolist()]
    sources: list[str | None] = [
        None if m < 0 else (OWN_ACTION if s else PROVIDER_CODE)
        for m, s in zip(mark.tolist(), source.tolist(), strict=True)
    ]
    return marks, sources


def absent_rows(
    game_id: str,
    frames: tuple[Sequence[int], Sequence[int], Sequence[int]],
    present: tuple[Sequence[int], Sequence[int], Sequence[str]],
    codes: Mapping[str, PlayerCodes],
    tolerance_us: int = TOLERANCE_US,
) -> pa.Table:
    """The ``tracking_absent`` rows: per frame and player whom the codes put on the pitch (rule 2 true, outside every
    band) and who has no row in the frame.

    Args:
        game_id: The match.
        frames: ``(period_id, frame_id, timestamp)`` of each frame of ``tracking``, once.
        present: ``(period_id, frame_id, player_id)`` of each row of ``tracking``.
        codes: Each player's codes.
        tolerance_us: The band around a coded instant.
    """
    period, frame, ts = (np.asarray(a, dtype=np.int64) for a in frames)
    keys = period * _PERIOD_STRIDE + ts
    frame_code = period * _PERIOD_STRIDE + frame
    row_period, row_frame = (np.asarray(a, dtype=np.int64) for a in present[:2])
    rows_of = _rows_by_player(present[2])
    row_code = row_period * _PERIOD_STRIDE + row_frame
    empty = np.empty(0, dtype=np.int64)
    out_period: list[int] = []
    out_frame: list[int] = []
    out_player: list[str] = []
    out_team: list[str] = []
    for pid, player_codes in codes.items():
        decided = PlayerCodes(team_id=player_codes.team_id, spans=player_codes.spans, instants=player_codes.instants)
        mark, _ = _player_marks(keys, decided, tolerance_us)
        on = mark == 1
        if not on.any():
            continue
        missing = on & ~np.isin(frame_code, row_code[rows_of.get(pid, empty)])
        idx = np.flatnonzero(missing)
        out_period.extend(period[idx].tolist())
        out_frame.extend(frame[idx].tolist())
        out_player.extend([pid] * idx.size)
        out_team.extend([player_codes.team_id] * idx.size)
    order = sorted(range(len(out_player)), key=lambda i: (out_period[i], out_frame[i], out_player[i]))
    columns = {
        "game_id": [game_id] * len(order),
        "period_id": [out_period[i] for i in order],
        "frame_id": [out_frame[i] for i in order],
        "player_id": [out_player[i] for i in order],
        "team_id": [out_team[i] for i in order],
    }
    return pa.table(columns, schema=TRACKING_ABSENT.schema)


def _micros(column: pa.ChunkedArray) -> list[int]:
    """A time column (``duration[us]``) with no null, as integer µs."""
    return column.cast(pa.int64()).to_pylist()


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
    if "player_id" in table.column_names:
        marks, sources = mark_rows(
            table.column("period_id").to_pylist(),
            _micros(table.column("timestamp")),
            table.column("player_id").to_pylist(),
            codes,
            tolerance_us,
        )
    else:
        marks, sources = [None] * n, [None] * n
    added = {"on_pitch": marks, "on_pitch_source": sources}
    schema = declared.schema
    arrays = [
        pa.array(added[f.name], type=f.type) if f.name in added else table.column(f.name).combine_chunks()
        for f in schema
    ]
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
    period = tracking.column("period_id").to_pylist()
    frame = tracking.column("frame_id").to_pylist()
    player = tracking.column("player_id").to_pylist()
    ts = _micros(tracking.column("timestamp"))
    first: dict[tuple[int, int], int] = {}
    for p, f, t in zip(period, frame, ts, strict=True):
        first.setdefault((p, f), t)
    frames = ([k[0] for k in first], [k[1] for k in first], list(first.values()))
    out[TRACKING_ABSENT.name] = absent_rows(game_id, frames, (period, frame, player), codes, tolerance_us)
    return out
