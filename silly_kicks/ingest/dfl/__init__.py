"""The DFL (Sportec / IDSSE) adapter of the typed ingestion format (ADR-142).

:func:`read_dfl_match` reads one match's DFL files (match information, events and, where held, positions) into the
common tables and the two DFL provider tables, ``events_dfl`` and ``tracking_dfl``.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from silly_kicks.ingest.dfl._errors import DflFileError
from silly_kicks.ingest.dfl._event_paths import EVENT_ATTRIBUTE_PATHS, FLAG_ELEMENT_PATHS
from silly_kicks.ingest.dfl._map import map_match
from silly_kicks.ingest.dfl._match_information import MATCH_INFORMATION_DFL, PLAYERS_DFL
from silly_kicks.ingest.dfl._read import read_events, read_match_information, read_positions
from silly_kicks.ingest.report import MatchTables
from silly_kicks.ingest.schema import (
    IdForm,
    Kind,
    TableSchema,
    column,
    register_provider_table,
)

__all__ = [
    "EVENTS_DFL",
    "EVENT_TYPES",
    "MATCH_INFORMATION_DFL",
    "OFFICIALS_TRACKING_DFL",
    "PLAYERS_DFL",
    "TRACKING_DFL",
    "DflFileError",
    "read_dfl_match",
]

EVENT_TYPES: frozenset[str] = frozenset(
    {path.split("@", 1)[0].split("/", 1)[0] for path, _ in EVENT_ATTRIBUTE_PATHS if not path.startswith("Event@")}
    | {"Delete", "RefereeBall"}
)
"""The DFL event type elements measured over the held matches: the domain of ``events.type`` for DFL."""


def _event_column(path: str, kind: Kind) -> pa.Field:
    if kind is Kind.ID:
        form = IdForm.INTEGER if path == "Event@EventId" else IdForm.TEXT
        return column(path, kind, nullable=True, id_form=form)
    return column(path, kind, nullable=True)


EVENTS_DFL: TableSchema = register_provider_table(
    TableSchema(
        name="events_dfl",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                column("event_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                column("copy_index", Kind.COUNT, nullable=False),
                *(_event_column(path, kind) for path, kind in EVENT_ATTRIBUTE_PATHS),
                *(column(path, Kind.FLAG, nullable=True) for path in FLAG_ELEMENT_PATHS),
            ]
        ),
        key=("game_id", "event_id", "copy_index"),
    )
)
"""One row per DFL event record in ``events``: each attribute path of the record, typed by its kind.

The key is the key of ``events``, so each row names one ``events`` row, also for an ``EventId`` that repeats.
"""

TRACKING_DFL: TableSchema = register_provider_table(
    TableSchema(
        name="tracking_dfl",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                column("period_id", Kind.PERIOD, nullable=False, domain=(1, 2, 3, 4, 5)),
                column("frame_id", Kind.FRAME, nullable=False),
                column("player_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER, sentinel="ball"),
                column("A", Kind.REAL, nullable=True),
                column("D", Kind.REAL, nullable=True),
                column("M", Kind.REAL, nullable=True),
                column("BallPossession", Kind.CODE, nullable=True, domain=("1", "2")),
            ]
        ),
        key=("game_id", "period_id", "frame_id", "player_id"),
    )
)
"""One row per ball and player frame in ``tracking``: the DFL frame attributes that ``tracking`` does not hold."""

OFFICIALS_TRACKING_DFL: TableSchema = register_provider_table(
    TableSchema(
        name="officials_tracking_dfl",
        schema=pa.schema(
            [
                column("game_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                column("period_id", Kind.PERIOD, nullable=False, domain=(1, 2, 3, 4, 5)),
                column("frame_id", Kind.FRAME, nullable=False),
                column("person_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
                column("A", Kind.REAL, nullable=True),
                column("D", Kind.REAL, nullable=True),
                column("M", Kind.REAL, nullable=True),
            ]
        ),
        key=("game_id", "period_id", "frame_id", "person_id"),
    )
)
"""One row per referee frame in ``officials_tracking``: the DFL frame attributes that it does not hold."""


def read_dfl_match(
    info_path: str | Path,
    events_path: str | Path,
    positions_path: str | Path | None = None,
) -> MatchTables:
    """Read one DFL match into its typed tables.

    Args:
        info_path: The match information XML.
        events_path: The events XML.
        positions_path: The positions XML; ``None`` for a match with events only.

    Returns:
        The tables by name and the ingestion report.

    Raises:
        DflFileError: for a damaged file (a value that does not read as its kind or domain, a record with no key
            value, no file-level fact), naming the file, the record and the field. New valid content that the
            declared schema does not know is set aside in ``left_out`` instead.
        IngestCheckError: for a table that fails one of the four checks that run on each table before it is
            returned (schema, domain, key, id form), naming the table and the check.

    Examples
    --------
    Read one match and write each table to Parquet::

        import pyarrow.parquet as pq
        from silly_kicks.ingest.dfl import read_dfl_match

        match = read_dfl_match("info.xml", "events.xml", "positions.xml")
        for name, table in match.tables.items():
            pq.write_table(table, f"{name}.parquet")
        print(match.report.left_out)  # left-out records per reason
    """
    positions = None if positions_path is None else read_positions(positions_path)
    files = {"dfl_match_information": info_path, "dfl_events": events_path, "dfl_positions": positions_path}
    try:
        return map_match(read_match_information(info_path), read_events(events_path), positions)
    except DflFileError as error:
        if error.file is not None or files.get(error.source) is None:
            raise
        raise error.in_file(files[error.source]) from None
