"""The error of a damaged StatsBomb file (ADR-142)."""

from __future__ import annotations

from silly_kicks.ingest.errors import ProviderFileError

__all__ = ["StatsbombFileError"]


class StatsbombFileError(ProviderFileError):
    """A damaged StatsBomb file: a field that does not read as its kind or domain, a record with no key value, a value
    that the format cannot hold, or a record of another match.

    Ingestion sets new valid content aside (``left_out``); a damaged file stops the match with this error. The message
    names the file, the record and the field.

    Examples:
        >>> error = StatsbombFileError("statsbomb_events", "record 41", "timestamp", "has no value")
        >>> str(error.in_file("3754058.json"))
        '3754058.json: record 41, field timestamp: has no value'
    """
