"""The Gradient Sports adapter of the typed ingestion format (ADR-142).

:func:`read_gradientsports_match` reads one match's GS delivery (metadata, roster and tracking files, and the events
file where given) into the common tables and the GS provider tables.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from silly_kicks.ingest.gradientsports._errors import GradientsportsFileError
from silly_kicks.ingest.gradientsports._map import map_match
from silly_kicks.ingest.gradientsports._read import (
    EVENTS_SOURCE,
    METADATA_SOURCE,
    ROSTER_SOURCE,
    TRACKING_SOURCE,
    read_events,
    read_metadata,
    read_roster,
    read_tracking,
)
from silly_kicks.ingest.gradientsports._tables import (
    EVENT_PLAYERS_GRADIENTSPORTS,
    EVENTS_GRADIENTSPORTS,
    FRAMES_GRADIENTSPORTS,
    MATCH_INFORMATION_GRADIENTSPORTS,
    TRACKING_GAME_EVENTS_GRADIENTSPORTS,
    TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS,
    TRACKING_SMOOTHED_GRADIENTSPORTS,
    TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS,
)
from silly_kicks.ingest.report import MatchTables

__all__ = [
    "EVENTS_GRADIENTSPORTS",
    "EVENT_PLAYERS_GRADIENTSPORTS",
    "FRAMES_GRADIENTSPORTS",
    "MATCH_INFORMATION_GRADIENTSPORTS",
    "TRACKING_GAME_EVENTS_GRADIENTSPORTS",
    "TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS",
    "TRACKING_SMOOTHED_GRADIENTSPORTS",
    "TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS",
    "GradientsportsFileError",
    "read_gradientsports_match",
]


def read_gradientsports_match(
    metadata_path: str | Path,
    roster_path: str | Path,
    tracking_path: str | Path | None,
    *,
    events_path: str | Path | None = None,
) -> MatchTables:
    """Read one Gradient Sports match into its typed tables.

    Args:
        metadata_path: The metadata JSON (a list that holds the match object).
        roster_path: The roster JSON.
        tracking_path: The tracking JSON lines, plain or bz2; ``None`` for a match with events only.
        events_path: The events JSON (a list of event records). With none, ``events``, ``events_gradientsports``
            and ``event_players_gradientsports`` have no rows.

    Returns:
        The tables by name and the ingestion report.

    Raises:
        GradientsportsFileError: for a damaged file (a value that does not read as its kind or domain, a record with
            no key value, a record of another match, a jersey with no roster player), naming the file, the record and
            the field. New valid content that the declared structure does not know is set aside in ``left_out``.
        IngestCheckError: for a table that fails one of the four checks that run on each table before it is
            returned (schema, domain, key, id form), naming the table and the check.

    Examples
    --------
    Read one match and write each table to Parquet::

        import pyarrow.parquet as pq
        from silly_kicks.ingest.gradientsports import read_gradientsports_match

        match = read_gradientsports_match(
            "10502_metadata.json",
            "10502_roster.json",
            "10502_tracking.jsonl.bz2",
            events_path="10502_events.json",
        )
        for name, table in match.tables.items():
            pq.write_table(table, f"{name}.parquet")
        print(match.report.left_out)  # left-out records per reason
    """
    files: Mapping[str, str | Path] = {
        METADATA_SOURCE: metadata_path,
        ROSTER_SOURCE: roster_path,
        **({TRACKING_SOURCE: tracking_path} if tracking_path is not None else {}),
        **({EVENTS_SOURCE: events_path} if events_path is not None else {}),
    }
    try:
        records: Iterable[tuple[int, Mapping[str, object]]] = (
            read_tracking(tracking_path) if tracking_path is not None else ()
        )
        events: Sequence[Mapping[str, object]] | None = read_events(events_path) if events_path is not None else None
        return map_match(read_metadata(metadata_path), read_roster(roster_path), records, events)
    except GradientsportsFileError as error:
        if error.file is not None or error.source not in files:
            raise
        raise error.in_file(files[error.source]) from None
