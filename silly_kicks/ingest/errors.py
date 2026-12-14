"""The error of a damaged provider file (ADR-142); each provider adapter raises its own subclass."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

__all__ = ["ProviderFileError"]

_E = TypeVar("_E", bound="ProviderFileError")


class ProviderFileError(ValueError):
    """A damaged provider file: a field that does not read as its kind, a record with no key value, or no file-level
    fact.

    Ingestion sets new valid content aside (``left_out``); a damaged file stops the match with this error. The message
    names the file (or, before the reader knows it, the source), the record and the field.

    Examples:
        >>> error = ProviderFileError("gradientsports_tracking", "record 41", "period", "has no value (the key)")
        >>> str(error.in_file("10502_tracking.jsonl.bz2"))
        '10502_tracking.jsonl.bz2: record 41, field period: has no value (the key)'
    """

    def __init__(self, source: str, record: str, field: str, problem: str, file: str | None = None) -> None:
        self.source = source
        self.record = record
        self.field = field
        self.problem = problem
        self.file = file
        super().__init__(f"{source if file is None else file}: {record}, field {field}: {problem}")

    def in_file(self: _E, file: str | Path) -> _E:
        """The same error, of the same class, naming the file in place of the source.

        Examples:
            >>> error = ProviderFileError("dfl_events", "Event 3", "Event@EventId", "has no value (the key)")
            >>> error.in_file("events.xml").file
            'events.xml'
        """
        return type(self)(self.source, self.record, self.field, self.problem, str(file))
