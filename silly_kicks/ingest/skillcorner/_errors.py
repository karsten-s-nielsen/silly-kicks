"""The error of a damaged SkillCorner file (ADR-142)."""

from __future__ import annotations

from silly_kicks.ingest.errors import ProviderFileError

__all__ = ["SkillcornerFileError"]


class SkillcornerFileError(ProviderFileError):
    """A damaged SkillCorner file: a field that does not read as its kind or domain, a record with no key value, or a
    player who is no player of the match file.

    Ingestion sets new valid content aside (``left_out``); a damaged file stops the match with this error. The message
    names the file, the record and the field.

    Examples:
        >>> error = SkillcornerFileError("skillcorner_tracking", "record 41", "frame", "has no value")
        >>> str(error.in_file("1886347_tracking_extrapolated.jsonl"))
        '1886347_tracking_extrapolated.jsonl: record 41, field frame: has no value'
    """
