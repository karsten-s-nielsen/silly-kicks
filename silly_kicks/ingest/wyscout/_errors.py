"""The error of a damaged Wyscout file (ADR-142)."""

from __future__ import annotations

from silly_kicks.ingest.errors import ProviderFileError

__all__ = ["WyscoutFileError"]


class WyscoutFileError(ProviderFileError):
    """A damaged Wyscout file: a field that does not read as its kind or domain, a record with no key value, a value
    that the format cannot hold, a reference that the files do not hold, or a matches file and an events file that do
    not pair.

    Ingestion sets new valid content aside (``left_out``); a damaged file stops the read with this error. The message
    names the file, the record and the field.

    Examples:
        >>> error = WyscoutFileError("wyscout_events", "record 41", "eventSec", "has no value")
        >>> str(error.in_file("events_Italy.json"))
        'events_Italy.json: record 41, field eventSec: has no value'
    """
