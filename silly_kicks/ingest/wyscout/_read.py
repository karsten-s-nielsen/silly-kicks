"""The file read of the Wyscout adapter: the only I/O (ADR-142).

Each reader parses one delivered file of the Wyscout v2 public set into plain Python records and does nothing else;
the map (:mod:`silly_kicks.ingest.wyscout._map`) gives them their types. Each file is one JSON list of objects. The
events file is parsed with each JSON number that has a fraction read as its exact decimal (``eventSec``), so that the
time in µs comes from the text and not from a float.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path

from silly_kicks.ingest.wyscout._errors import WyscoutFileError

__all__ = [
    "COACHES_SOURCE",
    "COMPETITIONS_SOURCE",
    "EVENTS_SOURCE",
    "MATCHES_SOURCE",
    "PLAYERS_SOURCE",
    "REFEREES_SOURCE",
    "TEAMS_SOURCE",
    "read_records",
]

MATCHES_SOURCE = "wyscout_matches"
EVENTS_SOURCE = "wyscout_events"
PLAYERS_SOURCE = "wyscout_players"
TEAMS_SOURCE = "wyscout_teams"
COMPETITIONS_SOURCE = "wyscout_competitions"
COACHES_SOURCE = "wyscout_coaches"
REFEREES_SOURCE = "wyscout_referees"


def read_records(path: str | Path, source: str) -> Sequence[Mapping[str, object]]:
    """The records of one file: a JSON list of objects, in file order.

    In the events file (``source`` :data:`EVENTS_SOURCE`) a number with a fraction or an exponent reads as a
    :class:`~decimal.Decimal`, exact to its text; in each other file it reads as a float.

    Raises:
        WyscoutFileError: for a file that does not decode as UTF-8 or parse as JSON (the published ``referees.json`` is
            cut, so it does not parse), or that is not a list of objects. The error names the source; the reader
            names the file.
    """
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise WyscoutFileError(source, "the file", "the file", f"does not read: {error}") from None
    try:
        document = json.loads(text, parse_float=Decimal) if source == EVENTS_SOURCE else json.loads(text)
    except json.JSONDecodeError as error:
        raise WyscoutFileError(source, "the file", "the file", f"is not JSON: {error}") from None
    if not isinstance(document, list) or not all(isinstance(item, dict) for item in document):
        raise WyscoutFileError(source, "the file", "the file", "is not a JSON list of objects")
    return document
