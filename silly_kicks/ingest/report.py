"""The ingestion report and the ``left_out`` table (ADR-142).

A record with no period, no time, a period outside the domain or an id with no integer form has no row in
``events`` or ``tracking``. Its whole record goes to ``left_out`` as JSON text, with its reason, so each field
keeps a home. Ingestion never raises for a left-out record; :class:`IngestReport` counts them.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd
import pyarrow as pa

from silly_kicks.ingest.schema import LEFT_OUT, LEFT_OUT_REASONS

__all__ = ["IngestReport", "LeftOutRows", "MatchTables", "to_pandas"]


def _frozen_counts(name: str, counts: Mapping[str, int]) -> Mapping[str, int]:
    for key, count in counts.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{name}[{key!r}] is {count!r}; a count is an int of 0 or more")
    return MappingProxyType(dict(counts))


@dataclass(frozen=True)
class IngestReport:
    """What one ingestion read and wrote.

    Attributes:
        records_read: The source records read.
        rows_written: The rows written, per table name.
        left_out: The ``left_out`` rows, per reason.
        undeclared_qualifier_ids: Opta only: each undeclared valued qualifier id and the events that hold it.
        unchecked_periods: The periods whose provider direction no keeper checked (``periods.direction_source``
            ``provider_unchecked``; spec §8.2). The released orientation guard warns for such a period; ingestion
            counts it.
        unoriented_periods: The periods with no direction (``periods.home_attacks_right`` null; spec §8.2): the
            provider gives none and nothing can check the period, or the keeper check disagrees with the provider and
            the GS team-list swap test cannot decide (C-402). Their positions are null. A provider with event
            positions in the acting team's direction and no tracking (StatsBomb, Wyscout) has ``home_attacks_right``
            null and positions not null, and such a period is not counted.
        swapped_periods: The periods whose two team lists were found swapped and put back under the right teams
            (``periods.team_lists_swapped`` true; GS only; spec §8.3).

    Examples:
        >>> report = IngestReport(records_read=3, rows_written={"events": 2}, left_out={"no_time": 1})
        >>> report.records_read, dict(report.left_out)
        (3, {'no_time': 1})
    """

    records_read: int
    rows_written: Mapping[str, int] = field(default_factory=dict)
    left_out: Mapping[str, int] = field(default_factory=dict)
    undeclared_qualifier_ids: Mapping[str, int] = field(default_factory=dict)
    unchecked_periods: int = 0
    unoriented_periods: int = 0
    swapped_periods: int = 0

    def __post_init__(self) -> None:
        for name in (
            "records_read",
            "unchecked_periods",
            "unoriented_periods",
            "swapped_periods",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} is {value!r}; a count is an int of 0 or more")
        unknown = sorted(set(self.left_out) - LEFT_OUT_REASONS)
        if unknown:
            raise ValueError(f"left_out reasons {unknown} are not in {sorted(LEFT_OUT_REASONS)}")
        object.__setattr__(self, "rows_written", _frozen_counts("rows_written", self.rows_written))
        object.__setattr__(self, "left_out", _frozen_counts("left_out", self.left_out))
        object.__setattr__(
            self, "undeclared_qualifier_ids", _frozen_counts("undeclared_qualifier_ids", self.undeclared_qualifier_ids)
        )


@dataclass(frozen=True)
class MatchTables:
    """The typed tables of one match, by table name, and the report of the ingestion (each provider adapter).

    Examples
    --------
    Read the events table and the report of one match::

        match = read_dfl_match("info.xml", "events.xml", "positions.xml")
        events = match.tables["events"]
        print(match.report.rows_written["events"], events.num_rows)
    """

    tables: Mapping[str, pa.Table]
    report: IngestReport


class LeftOutRows:
    """Collect the left-out records of one match, then give the ``left_out`` table and its counts.

    Examples:
        >>> rows = LeftOutRows("3833")
        >>> rows.add("gradientsports_events", "period_outside_domain", 41, {"period": 0})
        >>> rows.counts(), rows.table().num_rows
        ({'period_outside_domain': 1}, 1)
    """

    def __init__(self, game_id: str) -> None:
        self._game_id = game_id
        self._rows: list[dict[str, object]] = []
        self._keys: set[tuple[str, int]] = set()

    def add(self, source: str, reason: str, record_index: int, record: Mapping[str, object] | str) -> None:
        """Add one whole record.

        Args:
            source: The file and record kind (``"dfl_events"``, ``"opta_event"``, ...).
            reason: One of :data:`~silly_kicks.ingest.schema.LEFT_OUT_REASONS`.
            record_index: The record's position in its file (an Opta event: its ``sequence``).
            record: The whole source record: a mapping, written as JSON text, or the source text itself (an XML
                element, a CSV line), written as a JSON string. A NaN, the source's missing value, is written as
                ``null``; a numpy scalar as its Python value.

        Raises:
            ValueError: for an unknown reason, or a second record with one ``source`` and ``record_index``.
            TypeError: for a value with no JSON form (an infinite float, a date, bytes, a non-text key, ...): the
                writer refuses it instead of writing it as text.

        Examples:
            >>> rows = LeftOutRows("g")
            >>> rows.add("sc_tracking", "no_period", 0, {"frame": 1})
            >>> rows.table().column("record").to_pylist()
            ['{"frame": 1}']
        """
        if reason not in LEFT_OUT_REASONS:
            raise ValueError(f"reason {reason!r} is not in {sorted(LEFT_OUT_REASONS)}")
        key = (source, record_index)
        if key in self._keys:
            raise ValueError(f"record {record_index} of {source} is left out twice")
        self._keys.add(key)
        text = json.dumps(_json_ready(record), ensure_ascii=False, allow_nan=False)
        self._rows.append(
            {
                "game_id": self._game_id,
                "source": source,
                "reason": reason,
                "record_index": record_index,
                "record": text,
            }
        )

    def extend(self, other: LeftOutRows) -> None:
        """Add the rows of ``other`` after these, in their order: a reader that maps one file before another keeps the
        order of the files in ``left_out``.

        Raises:
            ValueError: for another match, or a ``source`` and ``record_index`` that both hold.

        Examples:
            >>> first, later = LeftOutRows("g"), LeftOutRows("g")
            >>> later.add("events", "no_time", 3, {})
            >>> first.add("tracking", "no_period", 9, {})
            >>> first.extend(later)
            >>> first.table().column("source").to_pylist()
            ['tracking', 'events']
        """
        if other._game_id != self._game_id:
            raise ValueError(f"the rows of match {other._game_id!r} are not rows of match {self._game_id!r}")
        both = self._keys & other._keys
        if both:
            source, record_index = min(both)
            raise ValueError(f"record {record_index} of {source} is left out twice")
        self._keys |= other._keys
        self._rows.extend(other._rows)

    def counts(self) -> dict[str, int]:
        """Return the number of left-out records per reason.

        Examples:
            >>> rows = LeftOutRows("g")
            >>> rows.add("f", "no_time", 0, {})
            >>> rows.add("f", "no_time", 1, {})
            >>> rows.counts()
            {'no_time': 2}
        """
        return dict(Counter(str(row["reason"]) for row in self._rows))

    def table(self) -> pa.Table:
        """Return the ``left_out`` table, in the order the records were added.

        Examples:
            >>> rows = LeftOutRows("g")
            >>> rows.add("f", "no_time", 7, "<Event/>")
            >>> rows.table().select(["record_index", "reason"]).to_pylist()
            [{'record_index': 7, 'reason': 'no_time'}]
        """
        return pa.Table.from_pylist(self._rows, schema=LEFT_OUT.schema)


def _json_ready(value: object) -> object:
    """The value with each part in a JSON type; a NaN becomes ``None``. Refuses a value with no JSON form."""
    if isinstance(value, Mapping):
        out: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"record key {key!r} is not text")
            out[key] = _json_ready(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            raise TypeError(f"record value {value!r} has no JSON form")
        return value
    raise TypeError(f"record value of type {type(value).__name__} has no JSON form")


def to_pandas(table: pa.Table) -> pd.DataFrame:
    """Return the pandas view of a typed table, with the pyarrow backend only.

    The numpy backend changes types (an ``int64`` column with a null reads as ``float64``; a ``bool`` column with
    a null reads as ``object``), so this view keeps each column's Arrow type (``pd.ArrowDtype``).

    Examples:
        >>> import pyarrow as pa
        >>> frame = to_pandas(pa.table({"frame_id": pa.array([2**53 + 1, None], pa.int64())}))
        >>> str(frame["frame_id"].dtype), int(frame["frame_id"].iloc[0])
        ('int64[pyarrow]', 9007199254740993)
    """
    return table.to_pandas(types_mapper=pd.ArrowDtype)
