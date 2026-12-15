"""The Wyscout v2 adapter of the typed ingestion format (ADR-142).

:func:`read_wyscout_matches` reads the matches of one competition's files of the Wyscout v2 public set (Pappalardo et
al., 2019; CC BY 4.0) into the common tables and the Wyscout provider tables, one match at a time, parsing each file
once. :func:`read_wyscout_match` reads one match. ``events.type`` is the code pair (``8/85``); the names of the codes
are one join away, in ``events_wyscout`` (``eventName``, ``subEventName``). A bench player with no record in the
players file is held in ``players_wyscout`` only: it has no ``players`` row, because nothing in the files decides its
keeper flag. A referee that a match record gives twice, with two roles, has one ``persons`` row with the first role in
file order; the item with the other role is in ``left_out`` (``key_held_twice``).

Placeholder positions. The files give a placeholder position as exactly (0, 0) or (100, 100). In 17 slots (a code
pair and its start or end) every present position is a placeholder, so ``events`` holds no position in that slot,
and ``events_wyscout`` keeps the given numbers (``given_start_x`` and the three others): ``10/100`` end, ``5/50``
end, ``5/51`` start and end, ``6/`` end, ``9/90`` and ``9/91`` start, ``4/40`` start, ``3/34`` start, ``3/33`` end,
and ``2/21`` to ``2/27`` end. In the slots below only a share of the positions is at (0, 0) or (100, 100). These
positions stay as given, because a single position does not show that it is a placeholder: a corner kick starts at a
real corner, so most of the ``3/30`` start share is real positions. Share of the present positions, measured on the 7
competitions of the public set (3,251,294 events):

========== ====== ========== ======
slot       share  slot       share
========== ====== ========== ======
3/30 start 0.490  3/31 end   0.009
8/80 end   0.212  7/72 end   0.006
3/35 end   0.111  8/84 end   0.005
4/40 end   0.096  8/83 end   0.004
3/32 end   0.095  8/82 end   0.004
3/30 end   0.080  8/81 end   0.003
9/90 end   0.038  5/50 start 0.003
1/13 end   0.025  3/36 end   0.002
1/10 end   0.021  8/86 end   0.002
1/12 end   0.017  8/85 end   0.001
1/11 end   0.017  3/31 start 0.001
3/34 end   0.012  7/70 end   0.001
7/71 end   0.010  3/36 start <0.001
9/91 end   0.010  7/72 start <0.001
========== ====== ========== ======

Escape text. Each text of the matches file and of each shared file (players, teams, competitions, coaches,
referees) that holds the six-character text of an escape (a backslash, ``u``, four hex digits) carries the character
that the escape names; any other backslash stays as given. The two event labels (``eventName``, ``subEventName``)
stay as given.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from silly_kicks.ingest.report import MatchTables
from silly_kicks.ingest.wyscout._errors import WyscoutFileError
from silly_kicks.ingest.wyscout._map import Prepared, map_match, prepare, selected_places
from silly_kicks.ingest.wyscout._read import (
    COACHES_SOURCE,
    COMPETITIONS_SOURCE,
    EVENTS_SOURCE,
    MATCHES_SOURCE,
    PLAYERS_SOURCE,
    REFEREES_SOURCE,
    TEAMS_SOURCE,
    read_records,
)
from silly_kicks.ingest.wyscout._tables import (
    EVENTS_WYSCOUT,
    EVENTS_WYSCOUT_TAGS,
    MATCH_INFORMATION_WYSCOUT,
    PERSONS_WYSCOUT,
    PLAYERS_WYSCOUT,
    SUBSTITUTIONS_WYSCOUT,
    TEAMS_WYSCOUT,
)

__all__ = [
    "EVENTS_WYSCOUT",
    "EVENTS_WYSCOUT_TAGS",
    "MATCH_INFORMATION_WYSCOUT",
    "PERSONS_WYSCOUT",
    "PLAYERS_WYSCOUT",
    "SUBSTITUTIONS_WYSCOUT",
    "TEAMS_WYSCOUT",
    "WyscoutFileError",
    "read_wyscout_match",
    "read_wyscout_matches",
]


def _named(error: WyscoutFileError, files: Mapping[str, str | Path | None]) -> WyscoutFileError:
    path = files.get(error.source)
    return error if error.file is not None or path is None else error.in_file(path)


def _each(prepared: Prepared, places: Sequence[int], files: Mapping[str, str | Path | None]) -> Iterator[MatchTables]:
    for place in places:
        try:
            tables = map_match(prepared, place)
        except WyscoutFileError as error:
            raise _named(error, files) from None
        yield tables


def read_wyscout_matches(
    matches_path: str | Path,
    events_path: str | Path,
    players_path: str | Path,
    teams_path: str | Path,
    competitions_path: str | Path,
    *,
    match_ids: Sequence[str] | None = None,
    coaches_path: str | Path | None = None,
    referees_path: str | Path | None = None,
) -> Iterator[MatchTables]:
    """Read the matches of one competition's files, one match at a time, parsing each file once.

    At the call it parses each file, checks that the matches file and the events file pair, and checks
    ``match_ids``; so an error of the files or of ``match_ids`` comes at the call, before any iteration. It then
    returns an iterator that gives each match's tables in the order of the matches file and keeps no reference to a
    match it has given. An error of one match's records comes when that match is built. A failed check of one match
    raises and ends the iteration; ``match_ids`` selects the other matches.

    Args:
        matches_path: One competition's matches file (``matches_<competition>.json``).
        events_path: The same competition's events file (``events_<competition>.json``).
        players_path: The set's ``players.json``.
        teams_path: The set's ``teams.json``.
        competitions_path: The set's ``competitions.json``.
        match_ids: The matches to read; ``None`` reads every match of the file, and ``[]`` reads none (after the
            parse and the checks). The matches come in the order of the matches file.
        coaches_path: The set's ``coaches.json``, where the caller has it. Without it each coach is a ``persons`` row
            with its id and no name.
        referees_path: The set's ``referees.json``, where the caller has it (the published file is cut, so it does not
            read). Without it each referee is a ``persons`` row with its id and role and no name.

    Returns:
        An iterator of each match's tables by name and its ingestion report.

    Raises:
        TypeError: for a bare text as ``match_ids``: give a sequence of ids.
        WyscoutFileError: for a damaged file, naming the file, the record and the field: a file that does not parse,
            a value that does not read as its kind, a record with no key value, an id held twice, an event of a match
            that the matches file does not hold, a held match with no event, or an id of ``match_ids`` that is unknown
            or given twice. New valid content that the declared structure does not know is set aside in ``left_out``.
        IngestCheckError: for a table that fails one of the four checks that run on each table before it is
            returned (schema, domain, key, id form), naming the table and the check.

    Examples
    --------
    Read each match of one competition and write its events to Parquet::

        import pyarrow.parquet as pq
        from silly_kicks.ingest.wyscout import read_wyscout_matches

        for match in read_wyscout_matches(
            "matches/matches_Italy.json",
            "events/events_Italy.json",
            "players.json",
            "teams.json",
            "competitions.json",
            coaches_path="coaches.json",
        ):
            game_id = match.tables["metadata"].column("game_id")[0].as_py()
            pq.write_table(match.tables["events"], f"events_{game_id}.parquet")
    """
    files: Mapping[str, str | Path | None] = {
        MATCHES_SOURCE: matches_path,
        EVENTS_SOURCE: events_path,
        PLAYERS_SOURCE: players_path,
        TEAMS_SOURCE: teams_path,
        COMPETITIONS_SOURCE: competitions_path,
        COACHES_SOURCE: coaches_path,
        REFEREES_SOURCE: referees_path,
    }
    if isinstance(match_ids, (str, bytes)):
        raise TypeError("match_ids is a sequence of match ids, not one text: give [match_id]")
    try:
        prepared = prepare(
            read_records(matches_path, MATCHES_SOURCE),
            read_records(events_path, EVENTS_SOURCE),
            read_records(players_path, PLAYERS_SOURCE),
            read_records(teams_path, TEAMS_SOURCE),
            read_records(competitions_path, COMPETITIONS_SOURCE),
            None if coaches_path is None else read_records(coaches_path, COACHES_SOURCE),
            None if referees_path is None else read_records(referees_path, REFEREES_SOURCE),
        )
        places = selected_places(prepared, match_ids)
    except WyscoutFileError as error:
        raise _named(error, files) from None
    return _each(prepared, places, files)


def read_wyscout_match(
    matches_path: str | Path,
    events_path: str | Path,
    players_path: str | Path,
    teams_path: str | Path,
    competitions_path: str | Path,
    *,
    match_id: str,
    coaches_path: str | Path | None = None,
    referees_path: str | Path | None = None,
) -> MatchTables:
    """Read one Wyscout v2 match into its typed tables.

    Each call parses the whole competition files (matches and events) and the shared files. To read more than one
    match of a competition, use :func:`read_wyscout_matches`, which parses each file once. This is the match that
    ``read_wyscout_matches(..., match_ids=[match_id])`` gives.

    Args:
        matches_path: One competition's matches file.
        events_path: The same competition's events file.
        players_path: The set's ``players.json``.
        teams_path: The set's ``teams.json``.
        competitions_path: The set's ``competitions.json``.
        match_id: The match to read (its ``wyId``).
        coaches_path: The set's ``coaches.json``, where the caller has it.
        referees_path: The set's ``referees.json``, where the caller has it.

    Returns:
        The tables by name and the ingestion report.

    Raises:
        WyscoutFileError: as :func:`read_wyscout_matches`.
        IngestCheckError: as :func:`read_wyscout_matches`.

    Examples
    --------
    Read one match and write each table to Parquet::

        import pyarrow.parquet as pq
        from silly_kicks.ingest.wyscout import read_wyscout_match

        match = read_wyscout_match(
            "matches/matches_Italy.json",
            "events/events_Italy.json",
            "players.json",
            "teams.json",
            "competitions.json",
            match_id="1234567",
        )
        for name, table in match.tables.items():
            pq.write_table(table, f"{name}.parquet")
    """
    (match,) = read_wyscout_matches(
        matches_path,
        events_path,
        players_path,
        teams_path,
        competitions_path,
        match_ids=[match_id],
        coaches_path=coaches_path,
        referees_path=referees_path,
    )
    return match
