"""The error of a damaged Gradient Sports file (ADR-142)."""

from __future__ import annotations

from silly_kicks.ingest.errors import ProviderFileError

__all__ = ["GradientsportsFileError"]


class GradientsportsFileError(ProviderFileError):
    """A damaged Gradient Sports file: a field that does not read as its kind or domain, a record with no key value,
    no file-level fact, or a record of another match.

    Ingestion sets new valid content aside (``left_out``); a damaged file stops the match with this error. The message
    names the file, the record and the field.

    Examples:
        >>> error = GradientsportsFileError("gradientsports_tracking", "record 41", "frameNum", "has no value")
        >>> str(error.in_file("10502_tracking.jsonl.bz2"))
        '10502_tracking.jsonl.bz2: record 41, field frameNum: has no value'
    """
