"""DFL source values: each DFL attribute text read as the value of its kind (ADR-142).

One reading for each kind, shared by the maps of the DFL files.
"""

from __future__ import annotations

from datetime import timedelta

from silly_kicks.ingest._instants import EPOCH, instant_us, read_instant
from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text
from silly_kicks.ingest.schema import Kind

_EPOCH = EPOCH
_US = timedelta(microseconds=1)
# One time rule for every provider: a DFL time has an offset, so no offset does not read.
_instant = read_instant
_instant_us = instant_us


def _real(text: str | None) -> float | None:
    return None if text is None or text == "" else float(text)


def _metres_per_second(text: str | None) -> float | None:
    """The speed ``S`` of a frame. DFL gives km/h, and the format has m/s for each provider (ADR-145)."""
    speed = _real(text)
    return None if speed is None else speed / 3.6


def _count(text: str | None) -> int | None:
    if text is None or text == "":
        return None
    value = integer_id_text(text)  # the integer spellings; raises on a fraction
    return None if value is None else int(value)


def _value(path: str, kind: Kind, text: str) -> object:
    """One DFL attribute text as the value of its kind."""
    if kind in (Kind.CODE, Kind.TEXT):
        return text
    if kind is Kind.ID:
        return integer_id_text(text) if path == "Event@EventId" else text
    if kind in (Kind.COUNT, Kind.FRAME):
        try:
            return _count(text)
        except IdNotIntegerError as error:
            raise ValueError(f"DFL path {path}: {text!r} is not a whole number") from error
    if kind is Kind.REAL:
        return _real(text)
    if kind is Kind.INSTANT:
        return None if text == "" else _instant_us(text)
    raise ValueError(f"DFL path {path}: kind {kind.value} has no DFL reading")


def _flag(text: str | None) -> bool | None:
    if text is None or text == "":
        return None
    lowered = text.lower()
    if lowered not in ("true", "false"):
        raise ValueError(f"DFL flag {text!r} is not true or false")
    return lowered == "true"
