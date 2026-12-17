"""The SkillCorner adapter of the typed ingestion format (ADR-142).

:func:`read_skillcorner_match` reads one match's SkillCorner delivery (the match file and the tracking file, in any of
the three artifact forms: JSON lines, a gzip JSON array, or Parquet; and the dynamic events file where given, CSV or
Parquet) into the common tables and the SkillCorner provider tables.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from silly_kicks.ingest.report import MatchTables
from silly_kicks.ingest.skillcorner._errors import SkillcornerFileError
from silly_kicks.ingest.skillcorner._map import map_match
from silly_kicks.ingest.skillcorner._read import (
    EVENTS_SOURCE,
    MATCH_SOURCE,
    TRACKING_SOURCE,
    read_events,
    read_match,
    read_tracking,
)
from silly_kicks.ingest.skillcorner._tables import (
    EVENTS_SKILLCORNER,
    FRAMES_SKILLCORNER,
    MATCH_INFORMATION_SKILLCORNER,
    PERIODS_SKILLCORNER,
    PLAYER_PERIODS_SKILLCORNER,
    PLAYER_SEQUENCES_SKILLCORNER,
    PLAYERS_SKILLCORNER,
)

__all__ = [
    "EVENTS_SKILLCORNER",
    "FRAMES_SKILLCORNER",
    "MATCH_INFORMATION_SKILLCORNER",
    "PERIODS_SKILLCORNER",
    "PLAYERS_SKILLCORNER",
    "PLAYER_PERIODS_SKILLCORNER",
    "PLAYER_SEQUENCES_SKILLCORNER",
    "SkillcornerFileError",
    "read_skillcorner_match",
]


def read_skillcorner_match(
    match_path: str | Path,
    tracking_path: str | Path | None,
    *,
    events_path: str | Path | None = None,
) -> MatchTables:
    """Read one SkillCorner match into its typed tables.

    Args:
        match_path: The match JSON (form A ``*_match.json``, form C ``*_metadata.json``).
        tracking_path: The tracking file: JSON lines (form A ``*_tracking_extrapolated.jsonl``), a gzip JSON array
            (form B ``tracking.json.gz``) or Parquet (form C ``*_tracking.parquet``); the container is read from the
            file's first bytes. With none, the tables hold the events alone: no frame, and a direction of play that
            no keeper confirms.
        events_path: The dynamic events file: CSV (form A ``*_dynamic_events.csv``) or Parquet (form C
            ``*_events.parquet``), read from the file's first bytes. With none, ``events`` and ``events_skillcorner``
            have no rows.

    Returns:
        The tables by name and the ingestion report.

    Raises:
        SkillcornerFileError: for a damaged file (a value that does not read as its kind or domain, a record with no
            key value, a player who is no player of the match file), naming the file, the record and the field. New
            valid content that the declared structure does not know is set aside in ``left_out``.
        IngestCheckError: for a table that fails one of the four checks that run on each table before it is
            returned (schema, domain, key, id form), naming the table and the check.

    Examples
    --------
    Read one match and write each table to Parquet::

        import pyarrow.parquet as pq
        from silly_kicks.ingest.skillcorner import read_skillcorner_match

        match = read_skillcorner_match(
            "1886347_match.json",
            "1886347_tracking_extrapolated.jsonl",
            events_path="1886347_dynamic_events.csv",
        )
        for name, table in match.tables.items():
            pq.write_table(table, f"{name}.parquet")
        print(match.report.left_out)  # left-out records per reason
    """
    files: Mapping[str, str | Path] = {
        MATCH_SOURCE: match_path,
        **({TRACKING_SOURCE: tracking_path} if tracking_path is not None else {}),
        **({EVENTS_SOURCE: events_path} if events_path is not None else {}),
    }
    try:
        events = read_events(events_path) if events_path is not None else None
        frames = read_tracking(tracking_path) if tracking_path is not None else ()
        return map_match(read_match(match_path), frames, events)
    except SkillcornerFileError as error:
        if error.file is not None or error.source not in files:
            raise
        raise error.in_file(files[error.source]) from None
