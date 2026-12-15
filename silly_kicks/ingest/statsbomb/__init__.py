"""The StatsBomb adapter of the typed ingestion format (ADR-142).

:func:`read_statsbomb_match` reads one StatsBomb match (the match object, the events file, and the lineups and 360
files where held) into the common tables and the StatsBomb provider tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from silly_kicks.ingest.report import MatchTables
from silly_kicks.ingest.statsbomb._errors import StatsbombFileError
from silly_kicks.ingest.statsbomb._map import map_match
from silly_kicks.ingest.statsbomb._read import (
    EVENTS_SOURCE,
    LINEUPS_SOURCE,
    MATCH_SOURCE,
    THREE_SIXTY_SOURCE,
    read_events,
    read_lineups,
    read_match,
    read_three_sixty,
)
from silly_kicks.ingest.statsbomb._tables import (
    EVENTS_STATSBOMB,
    FREEZE_FRAMES_STATSBOMB,
    MATCH_INFORMATION_STATSBOMB,
    PERSONS_STATSBOMB,
    PLAYER_CARDS_STATSBOMB,
    PLAYER_POSITIONS_STATSBOMB,
    PLAYERS_STATSBOMB,
    SHOT_FREEZE_FRAME_PLAYERS_STATSBOMB,
    TACTICS_LINEUP_PLAYERS_STATSBOMB,
    TEAM_FORMATIONS_STATSBOMB,
    TEAM_LINEUP_EVENTS_STATSBOMB,
    TEAMS_STATSBOMB,
    THREE_SIXTY_FRAMES_STATSBOMB,
    VISIBLE_AREAS_STATSBOMB,
)

__all__ = [
    "EVENTS_STATSBOMB",
    "FREEZE_FRAMES_STATSBOMB",
    "MATCH_INFORMATION_STATSBOMB",
    "PERSONS_STATSBOMB",
    "PLAYERS_STATSBOMB",
    "PLAYER_CARDS_STATSBOMB",
    "PLAYER_POSITIONS_STATSBOMB",
    "SHOT_FREEZE_FRAME_PLAYERS_STATSBOMB",
    "TACTICS_LINEUP_PLAYERS_STATSBOMB",
    "TEAMS_STATSBOMB",
    "TEAM_FORMATIONS_STATSBOMB",
    "TEAM_LINEUP_EVENTS_STATSBOMB",
    "THREE_SIXTY_FRAMES_STATSBOMB",
    "VISIBLE_AREAS_STATSBOMB",
    "StatsbombFileError",
    "read_statsbomb_match",
]


def read_statsbomb_match(
    match_path: str | Path,
    events_path: str | Path,
    *,
    match_id: str | None = None,
    lineups_path: str | Path | None = None,
    three_sixty_path: str | Path | None = None,
) -> MatchTables:
    """Read one StatsBomb match into its typed tables.

    Args:
        match_path: The match object: the pining match file (one match object), or a competition's match list
            (``matches/<competition>_<season>.json``), from which ``match_id`` selects the match.
        events_path: The events JSON, plain or gzip.
        match_id: The match to read from a match list; not needed for a file of one match.
        lineups_path: The lineups JSON, where held. Without it ``players`` and the lineups tables have no rows.
        three_sixty_path: The StatsBomb 360 JSON, where held.

    Returns:
        The tables by name and the ingestion report.

    Raises:
        StatsbombFileError: for a damaged file (a value that does not read as its kind, a record with no key value,
            a value that the format cannot hold, a record of another match), naming the file, the record and the
            field. New valid content that the declared structure does not know is set aside in ``left_out``.
        IngestCheckError: for a table that fails one of the four checks that run on each table before it is
            returned (schema, domain, key, id form), naming the table and the check.

    Examples
    --------
    Read one match and write each table to Parquet::

        import pyarrow.parquet as pq
        from silly_kicks.ingest.statsbomb import read_statsbomb_match

        match = read_statsbomb_match(
            "statsbomb_3788741_metadata.json",
            "statsbomb_3788741_events.json.gz",
            lineups_path="statsbomb_3788741_roster.json",
        )
        for name, table in match.tables.items():
            pq.write_table(table, f"{name}.parquet")
        print(match.report.left_out)  # left-out records per reason
    """
    files: Mapping[str, str | Path | None] = {
        MATCH_SOURCE: match_path,
        EVENTS_SOURCE: events_path,
        LINEUPS_SOURCE: lineups_path,
        THREE_SIXTY_SOURCE: three_sixty_path,
    }
    try:
        lineups: Sequence[Mapping[str, object]] | None = None if lineups_path is None else read_lineups(lineups_path)
        three_sixty = None if three_sixty_path is None else read_three_sixty(three_sixty_path)
        return map_match(read_match(match_path, match_id), read_events(events_path), lineups, three_sixty)
    except StatsbombFileError as error:
        path = files.get(error.source)
        if error.file is not None or path is None:
            raise
        raise error.in_file(path) from None
