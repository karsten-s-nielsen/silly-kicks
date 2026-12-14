"""The file read of the SkillCorner adapter: the only I/O (ADR-142).

One adapter reads the three SkillCorner artifact forms (spec §2.2): the match file is JSON in each form; the tracking
file is JSON lines (form A), a gzip JSON array of the same frame records (form B), or Parquet (form C); the dynamic
events file is CSV (form A) or Parquet (form C). Each reader
parses one file into plain Python records and does nothing else; the map (:mod:`silly_kicks.ingest.skillcorner._map`)
gives them their types.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from silly_kicks.ingest.skillcorner._errors import SkillcornerFileError

__all__ = ["EVENTS_SOURCE", "MATCH_SOURCE", "TRACKING_SOURCE", "read_events", "read_match", "read_tracking"]

MATCH_SOURCE = "skillcorner_match"
TRACKING_SOURCE = "skillcorner_tracking"
EVENTS_SOURCE = "skillcorner_events"

_PARQUET = b"PAR1"
_GZIP = b"\x1f\x8b"
_BATCH_ROWS = 65_536


def read_match(path: str | Path) -> Mapping[str, object]:
    """The match object of a match file (form A ``*_match.json``, form C ``*_metadata.json``).

    Raises:
        SkillcornerFileError: for a file that is not JSON, or that is not one JSON object.
    """
    try:
        document = json.loads(Path(path).read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SkillcornerFileError(MATCH_SOURCE, "the file", "the file", f"is not JSON: {error}") from None
    if not isinstance(document, dict):
        raise SkillcornerFileError(MATCH_SOURCE, "the file", "the file", "is not one JSON object")
    return document


def _object(record: object, index: int) -> Mapping[str, object]:
    if not isinstance(record, dict):
        raise SkillcornerFileError(TRACKING_SOURCE, f"record {index}", "the record", "is not a JSON object")
    return record


def _parquet_records(path: str | Path, source: str = TRACKING_SOURCE) -> Iterator[tuple[int, Mapping[str, object]]]:
    """Each row of a Parquet file as a record."""
    index = 0
    try:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=_BATCH_ROWS):
            for record in batch.to_pylist():
                yield index, record
                index += 1
    except (pa.ArrowException, OSError) as error:  # a damaged Parquet file
        raise SkillcornerFileError(source, "the file", "the file", f"does not read: {error}") from None


def read_events(path: str | Path) -> tuple[bool, Iterator[tuple[int, Mapping[str, object]]]]:
    """The form and the records of a dynamic events file, with each record's index (0 is the first), in file order.

    The container is read from the file's first bytes: Parquet (``PAR1``; form C), else CSV with a header row (form
    A). The form is ``True`` for CSV, whose every value is a text (an empty cell is an empty text), and ``False`` for
    Parquet, whose values have the column's type.

    Raises:
        SkillcornerFileError: for a damaged Parquet file, text that is not UTF-8, or a CSV row whose number of cells is
            not the header's.
    """
    with Path(path).open("rb") as handle:
        head = handle.read(4)
    if head == _PARQUET:
        return False, _parquet_records(path, EVENTS_SOURCE)
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except ValueError as error:
        raise SkillcornerFileError(EVENTS_SOURCE, "the file", "the file", f"does not read: {error}") from None
    return True, _csv_records(text)


def _csv_records(text: str) -> Iterator[tuple[int, Mapping[str, object]]]:
    rows = csv.reader(io.StringIO(text, newline=""))
    header = next(rows, [])
    for index, cells in enumerate(rows):
        if len(cells) != len(header):
            raise SkillcornerFileError(
                EVENTS_SOURCE, f"record {index}", "the record", f"holds {len(cells)} cells, the header {len(header)}"
            )
        yield index, dict(zip(header, cells, strict=True))


def read_tracking(path: str | Path) -> Iterator[tuple[int, Mapping[str, object]]]:
    """Each frame record of a tracking file, with its index (0 is the first record), in file order.

    The container is read from the file's first bytes: Parquet (``PAR1``; one record per row, its columns the record's
    fields), gzip (a JSON array, or JSON lines), else JSON lines. A blank line is no record.

    Raises:
        SkillcornerFileError: for a file that does not read as its container (a damaged Parquet or gzip file, text
            that is not UTF-8), a record that is not a JSON object, or a file that is not JSON.
    """
    with Path(path).open("rb") as handle:
        head = handle.read(4)
    if head == _PARQUET:
        yield from _parquet_records(path)
        return
    raw = Path(path).read_bytes()
    try:
        text = (gzip.decompress(raw) if raw[:2] == _GZIP else raw).decode("utf-8")
    except (OSError, EOFError, ValueError) as error:  # a damaged gzip stream, or text that is not UTF-8
        raise SkillcornerFileError(TRACKING_SOURCE, "the file", "the file", f"does not read: {error}") from None
    if text.lstrip()[:1] == "[":
        try:
            document = json.loads(text)
        except json.JSONDecodeError as error:
            raise SkillcornerFileError(TRACKING_SOURCE, "the file", "the file", f"is not JSON: {error}") from None
        for index, record in enumerate(document):
            yield index, _object(record, index)
        return
    for index, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise SkillcornerFileError(
                TRACKING_SOURCE, f"record {index}", "the record", f"is not JSON: {error}"
            ) from None
        yield index, _object(record, index)
