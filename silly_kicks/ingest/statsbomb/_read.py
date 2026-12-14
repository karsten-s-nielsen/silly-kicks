"""The file read of the StatsBomb adapter: the only I/O (ADR-142).

Each reader parses one delivered file into plain Python records and does nothing else; the map
(:mod:`silly_kicks.ingest.statsbomb._map`) gives them their types. A file is plain JSON, or gzip where it starts with
the gzip magic (the pining form ``statsbomb_<id>_events.json.gz``).
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text
from silly_kicks.ingest.statsbomb._errors import StatsbombFileError

__all__ = [
    "EVENTS_SOURCE",
    "LINEUPS_SOURCE",
    "MATCH_SOURCE",
    "THREE_SIXTY_SOURCE",
    "read_events",
    "read_lineups",
    "read_match",
    "read_three_sixty",
]

EVENTS_SOURCE = "statsbomb_events"
MATCH_SOURCE = "statsbomb_match"
LINEUPS_SOURCE = "statsbomb_lineups"
THREE_SIXTY_SOURCE = "statsbomb_three_sixty"

_GZIP_MAGIC = b"\x1f\x8b"


def _json(path: str | Path, source: str) -> object:
    raw = Path(path).read_bytes()
    try:
        text = (gzip.decompress(raw) if raw[:2] == _GZIP_MAGIC else raw).decode("utf-8")
        return json.loads(text)
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as error:  # a damaged gzip stream, or not UTF-8
        raise StatsbombFileError(source, "the file", "the file", f"does not read: {error}") from None
    except json.JSONDecodeError as error:
        raise StatsbombFileError(source, "the file", "the file", f"is not JSON: {error}") from None


def _objects(document: object, source: str) -> Sequence[Mapping[str, object]]:
    if not isinstance(document, list) or not all(isinstance(item, dict) for item in document):
        raise StatsbombFileError(source, "the file", "the file", "is not a JSON list of objects")
    return document


def read_events(path: str | Path) -> Sequence[Mapping[str, object]]:
    """The event records of an events file: a JSON list of objects, in file order.

    Raises:
        StatsbombFileError: for a file that does not decompress, decode or parse, or that is not a list of objects.
    """
    return _objects(_json(path, EVENTS_SOURCE), EVENTS_SOURCE)


def _match_id(value: object, place: int | None) -> str | None:
    """A match id in its integer form (``3893795``, ``3893795.0`` and ``"3893795"`` are one id)."""
    try:
        return integer_id_text(value)
    except IdNotIntegerError:
        where = "the match_id given" if place is None else f"item {place}"
        raise StatsbombFileError(MATCH_SOURCE, where, "match_id", f"{value!r} has no integer form") from None


def read_match(path: str | Path, match_id: str | None = None) -> Mapping[str, object]:
    """The match object of a match file, in one of the two held forms.

    - The pining match file: one match object, or a JSON list that holds one.
    - A competition's match list (``matches/<competition>_<season>.json``): a JSON list of match objects, or of
      ``[match_id, match object]`` pairs. ``match_id`` selects the match.

    Raises:
        StatsbombFileError: for a file that does not read, a list with no match of ``match_id``, a list of more
            than one match with no ``match_id``, a pair whose id is not its object's ``match_id``, or a match id with
            no integer form.
    """
    document = _json(path, MATCH_SOURCE)
    if isinstance(document, dict):
        items: list[object] = [document]
    elif isinstance(document, list):
        items = []
        for place, item in enumerate(document):
            if isinstance(item, list) and len(item) == 2:  # a [match_id, match object] pair
                pair_id, item = item
                if isinstance(item, dict) and _match_id(pair_id, place) != _match_id(item.get("match_id"), place):
                    raise StatsbombFileError(
                        MATCH_SOURCE, f"item {place}", "match_id", f"{item.get('match_id')!r} is not its pair's id"
                    )
            items.append(item)
    else:
        raise StatsbombFileError(MATCH_SOURCE, "the file", "the file", "is not a match object or a list of them")
    if not all(isinstance(item, dict) for item in items):
        raise StatsbombFileError(MATCH_SOURCE, "the file", "the file", "holds an item that is not a match object")
    if match_id is not None:
        wanted = _match_id(match_id, None)
        found = [
            item
            for place, item in enumerate(items)
            if isinstance(item, dict) and _match_id(item.get("match_id"), place) == wanted
        ]
        if len(found) != 1:
            raise StatsbombFileError(
                MATCH_SOURCE, "the file", "match_id", f"holds {len(found)} matches of id {match_id!r}: one is read"
            )
        return found[0]
    found = [item for item in items if isinstance(item, dict)]
    if len(found) != 1:
        raise StatsbombFileError(
            MATCH_SOURCE, "the file", "the file", f"holds {len(items)} matches: give the match_id of the one to read"
        )
    return found[0]


def read_lineups(path: str | Path) -> Sequence[Mapping[str, object]]:
    """The team records of a lineups file: a JSON list of objects.

    Raises:
        StatsbombFileError: for a file that does not read, or that is not a list of objects.
    """
    return _objects(_json(path, LINEUPS_SOURCE), LINEUPS_SOURCE)


def read_three_sixty(path: str | Path) -> Sequence[Mapping[str, object]]:
    """The frame records of a StatsBomb 360 file: a JSON list of objects.

    Raises:
        StatsbombFileError: for a file that does not read, or that is not a list of objects.
    """
    return _objects(_json(path, THREE_SIXTY_SOURCE), THREE_SIXTY_SOURCE)
