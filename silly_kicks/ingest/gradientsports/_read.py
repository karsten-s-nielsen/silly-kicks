"""The file read of the Gradient Sports adapter: the only I/O (ADR-142).

Each reader parses one delivered file into plain Python records and does nothing else; the map
(:mod:`silly_kicks.ingest.gradientsports._map`) gives them their types.
"""

from __future__ import annotations

import bz2
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from silly_kicks.ingest.gradientsports._errors import GradientsportsFileError

__all__ = [
    "EVENTS_SOURCE",
    "METADATA_SOURCE",
    "ROSTER_SOURCE",
    "TRACKING_SOURCE",
    "read_events",
    "read_metadata",
    "read_roster",
    "read_tracking",
]

METADATA_SOURCE = "gradientsports_metadata"
ROSTER_SOURCE = "gradientsports_roster"
TRACKING_SOURCE = "gradientsports_tracking"
EVENTS_SOURCE = "gradientsports_events"


def _json(path: str | Path, source: str) -> object:
    try:
        return json.loads(Path(path).read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GradientsportsFileError(source, "the file", "the file", f"is not JSON: {error}") from None


def read_metadata(path: str | Path) -> Mapping[str, object]:
    """The match record of a metadata file: a JSON list that holds one object.

    Raises:
        GradientsportsFileError: for a file that is not JSON, or a list that does not hold exactly one object.
    """
    document = _json(path, METADATA_SOURCE)
    if not isinstance(document, list) or len(document) != 1 or not isinstance(document[0], dict):
        raise GradientsportsFileError(
            METADATA_SOURCE, "the file", "the file", "is not a JSON list that holds one match object"
        )
    return document[0]


def read_roster(path: str | Path) -> Sequence[Mapping[str, object]]:
    """The player records of a roster file: a JSON list of objects.

    Raises:
        GradientsportsFileError: for a file that is not JSON, or that is not a list of objects.
    """
    document = _json(path, ROSTER_SOURCE)
    if not isinstance(document, list) or not all(isinstance(item, dict) for item in document):
        raise GradientsportsFileError(ROSTER_SOURCE, "the file", "the file", "is not a JSON list of objects")
    return document


def read_events(path: str | Path) -> Sequence[Mapping[str, object]]:
    """The event records of an events file: a JSON list of objects, in file order.

    Raises:
        GradientsportsFileError: for a file that is not JSON, or that is not a list of objects.
    """
    document = _json(path, EVENTS_SOURCE)
    if not isinstance(document, list) or not all(isinstance(item, dict) for item in document):
        raise GradientsportsFileError(EVENTS_SOURCE, "the file", "the file", "is not a JSON list of objects")
    return document


def read_tracking(path: str | Path) -> Iterator[tuple[int, Mapping[str, object]]]:
    """Each frame record of a tracking file (JSON lines; bz2 where the file starts with the bz2 magic), with its
    line index (0 is the first line). A blank line is no record.

    Raises:
        GradientsportsFileError: for a file that does not decompress or decode as UTF-8, or a line that is not a
            JSON object.
    """
    raw = Path(path).read_bytes()
    try:
        text = (bz2.decompress(raw) if raw[:3] == b"BZh" else raw).decode("utf-8")
    except (OSError, EOFError, ValueError) as error:  # a damaged bz2 stream, or text that is not UTF-8
        raise GradientsportsFileError(TRACKING_SOURCE, "the file", "the file", f"does not read: {error}") from None
    for index, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise GradientsportsFileError(
                TRACKING_SOURCE, f"record {index}", "the record", f"is not JSON: {error}"
            ) from None
        if not isinstance(record, dict):
            raise GradientsportsFileError(TRACKING_SOURCE, f"record {index}", "the record", "is not a JSON object")
        yield index, record
