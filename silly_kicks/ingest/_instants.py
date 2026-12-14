"""The one reading of a provider instant, and of a date and time with no zone (ADR-142): the same on every supported
Python.

``datetime.fromisoformat`` reads fewer forms on 3.10 than on 3.11+ (no ``Z``; a fraction of 3 or 6 digits only), so
each adapter reads its instants here, never through it.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

__all__ = [
    "DATE_TIME_PRECISIONS",
    "EPOCH",
    "NO_ZONE_EPOCH",
    "date_time_precision",
    "date_time_us",
    "instant_us",
    "read_date_time",
    "read_instant",
]

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
NO_ZONE_EPOCH = datetime(1970, 1, 1)
DATE_TIME_PRECISIONS = ("minute", "second", *(f"fraction_{n}" for n in range(1, 7)))
"""The written precision of a date and time with no zone, one value for each form that :func:`read_date_time` reads:
to the minute, to the second, or with 1 to 6 fraction digits (``fraction_3`` is ``.274``, ``fraction_6`` is
``.243252``). With the value it gives back the text as written."""
_US = timedelta(microseconds=1)

_INSTANT = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?(?:(Z)|([+-])([01][0-9]|2[0-3]):([0-5][0-9]))?"
)
_DATE_TIME = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]{1,6}))?)?")


def read_instant(text: str, *, no_offset_is_utc: bool = False) -> datetime:
    """An ISO 8601 date and time with 0 to 6 fraction digits and an offset (``Z`` or ``+hh:mm``), in UTC.

    The offset's hours are 00 to 23 and its minutes 00 to 59.

    A time with 7 or more fraction digits does not read, because it is not a whole microsecond. A time with no offset
    reads only where the provider's rule says it is UTC (``no_offset_is_utc``); else it does not read.

    Examples:
        >>> read_instant("2023-05-27T15:30:06.4+02:00").isoformat()
        '2023-05-27T13:30:06.400000+00:00'
        >>> read_instant("2023-05-27T13:30:06.12Z") == read_instant("2023-05-27T13:30:06.12", no_offset_is_utc=True)
        True
    """
    found = _INSTANT.fullmatch(text)
    if found is None or (found.group(8) is None and found.group(9) is None and not no_offset_is_utc):
        raise ValueError(f"time {text!r} does not read (ISO 8601, 0 to 6 fraction digits, an offset)")
    year, month, day, hour, minute, second, fraction, zulu, sign, off_h, off_m = found.groups()
    if zulu or sign is None:
        offset = timedelta(0)
    else:
        offset = (1 if sign == "+" else -1) * timedelta(hours=int(off_h), minutes=int(off_m))
    local = datetime(
        int(year), int(month), int(day), int(hour), int(minute), int(second), int((fraction or "").ljust(6, "0"))
    )
    return (local - offset).replace(tzinfo=timezone.utc)


def instant_us(text: str, *, no_offset_is_utc: bool = False) -> int:
    """:func:`read_instant` as exact whole microseconds since the epoch (UTC).

    Examples:
        >>> instant_us("1970-01-01T00:00:01.5Z")
        1500000
    """
    return (read_instant(text, no_offset_is_utc=no_offset_is_utc) - EPOCH) // _US


def read_date_time(text: str) -> datetime:
    """An ISO 8601 date and time with no zone, as written: a ``datetime`` with no ``tzinfo`` (the no-zone kind).

    The time has minutes, and it can have seconds with 0 to 6 fraction digits. A time with minutes only
    (``2020-07-29T05:00``) is ISO 8601 with reduced precision: it names that minute, so it reads with seconds 0. A
    time with an offset or a ``Z`` does not read: a value that states its zone is an instant (:func:`read_instant`).

    Examples:
        >>> read_date_time("2020-07-29T05:00").isoformat()
        '2020-07-29T05:00:00'
        >>> read_date_time("2025-02-20T11:41:45.243252").isoformat()
        '2025-02-20T11:41:45.243252'
    """
    return _read_date_time(text)[0]


def _read_date_time(text: str) -> tuple[datetime, re.Match[str]]:
    """The one reading of a date and time with no zone: its value and its match (the written fields)."""
    found = _DATE_TIME.fullmatch(text)
    if found is None:
        raise ValueError(f"date and time {text!r} does not read (ISO 8601 with no zone, minutes to 6 fraction digits)")
    year, month, day, hour, minute, second, fraction = found.groups()
    value = datetime(
        int(year), int(month), int(day), int(hour), int(minute), int(second or 0), int((fraction or "").ljust(6, "0"))
    )
    return value, found


def date_time_precision(text: str) -> str:
    """The precision to which a date and time with no zone is written, one of :data:`DATE_TIME_PRECISIONS`.

    It reads the text by the same rule as :func:`read_date_time` and refuses what that function refuses. The value
    alone does not keep the form: ``2020-07-29T05:00`` and ``2020-07-29T05:00:00`` are one date and time, and so are
    ``.123`` and ``.123000``. The precision keeps it.

    Examples:
        >>> [date_time_precision(t) for t in ("2020-07-29T05:00", "2020-07-29T05:00:00", "2021-06-11T19:47:11.274")]
        ['minute', 'second', 'fraction_3']
    """
    _, found = _read_date_time(text)  # the same refusals: a form outside the rule, a field out of range (05:00:60)
    second, fraction = found.group(6), found.group(7)
    return "minute" if second is None else ("second" if fraction is None else f"fraction_{len(fraction)}")


def date_time_us(text: str) -> int:
    """:func:`read_date_time` as exact whole microseconds since 1970-01-01T00:00, with no zone.

    Examples:
        >>> date_time_us("1970-01-01T00:01"), date_time_us("1970-01-01T00:00:01.5")
        (60000000, 1500000)
    """
    return (read_date_time(text) - NO_ZONE_EPOCH) // _US
