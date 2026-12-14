"""The field readers of each JSON adapter's map (ADR-142): a declared structure, and one field read as its kind.

A map reads each field of a parsed record through :class:`FieldReader`, which raises the provider's file error (a
:class:`~silly_kicks.ingest.errors.ProviderFileError`) that names the file, the record and the field. :func:`undeclared`
finds new content: a key that the declared structure of a record does not know.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar

from silly_kicks.ingest.errors import ProviderFileError
from silly_kicks.ingest.ids import IdNotIntegerError

__all__ = ["FieldReader", "undeclared"]

_T = TypeVar("_T")


def undeclared(value: object, declared: object) -> bool:
    """Whether ``value`` holds a key that ``declared`` does not know, at any depth.

    In a declared structure, a mapping is an object (its declared keys), a one-item list is a list of that item, and
    ``None`` is a value.

    Examples:
        >>> undeclared({"a": 1, "b": [{"c": 2}]}, {"a": None, "b": [{"c": None}]})
        False
        >>> undeclared({"a": 1, "b": [{"d": 2}]}, {"a": None, "b": [{"c": None}]})
        True
    """
    if isinstance(declared, Mapping):
        if not isinstance(value, Mapping):
            return False  # a null or a value of another kind: the reader of the field decides
        return any(key not in declared or undeclared(item, declared[key]) for key, item in value.items())
    if isinstance(declared, list):
        return isinstance(value, list) and any(undeclared(item, declared[0]) for item in value)
    return False


class FieldReader:
    """Read one field of a record as its kind; a field that does not read raises the provider's file error.

    Examples:
        >>> from silly_kicks.ingest.errors import ProviderFileError
        >>> fields = FieldReader(ProviderFileError)
        >>> fields.required(int, "7", "match_file", "match", "id")
        7
        >>> fields.required(int, "x", "match_file", "match", "id")
        Traceback (most recent call last):
        ...
        silly_kicks.ingest.errors.ProviderFileError: match_file: match, field id: 'x' does not read as its kind
    """

    def __init__(self, error: type[ProviderFileError]) -> None:
        self.error = error

    def read(self, read: Callable[[object], _T], value: object, source: str, record: str, field: str) -> _T:
        """``read(value)``; a value that does not read raises the file error."""
        try:
            return read(value)
        except (ValueError, IdNotIntegerError):
            raise self.error(source, record, field, f"{value!r} does not read as its kind") from None

    def required(self, read: Callable[[object], _T | None], value: object, source: str, record: str, field: str) -> _T:
        """As :meth:`read`; a null raises the file error too."""
        result = self.read(read, value, source, record, field)
        if result is None:
            raise self.error(source, record, field, "has no value")
        return result

    def object(self, value: object, source: str, record: str, field: str) -> Mapping[str, object]:
        """A JSON object; another value raises the file error."""
        if not isinstance(value, Mapping):
            raise self.error(source, record, field, f"{value!r} is not an object")
        return value

    def list(self, value: object, source: str, record: str, field: str) -> Sequence[object]:
        """A JSON list (a null is an empty list); another value raises the file error."""
        if value is None:
            return ()
        if not isinstance(value, list):
            raise self.error(source, record, field, f"{value!r} is not a list")
        return value
