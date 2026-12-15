"""The error of a damaged DFL file (ADR-142)."""

from __future__ import annotations

from silly_kicks.ingest.errors import ProviderFileError

__all__ = ["DflFileError"]


class DflFileError(ProviderFileError):
    """A damaged DFL file: a field that does not read as its kind, a record with no key value, or no file-level fact.

    Ingestion sets new valid content aside (``left_out``); a damaged file stops the match with this error. The message
    names the file, the record and the field.

    Examples:
        >>> error = DflFileError("dfl_positions", "Frame 41", "N", "has no value (the key)")
        >>> str(error.in_file("positions.xml"))
        'positions.xml: Frame 41, field N: has no value (the key)'
        >>> type(error.in_file("positions.xml")).__name__
        'DflFileError'
    """
