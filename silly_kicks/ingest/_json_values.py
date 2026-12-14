"""The JSON value readers of the typed ingestion format: one JSON value read as its kind (ADR-142).

Each reader returns ``None`` for a null and raises :class:`ValueError` for a value that does not read as its kind; the
adapter's map turns that into its provider's file error, which names the file, the record and the field. The readers
serve each adapter whose files are JSON (Gradient Sports, SkillCorner, StatsBomb); an adapter keeps only its own
readers.
"""

from __future__ import annotations

import math
import re
from datetime import date

from silly_kicks.ingest._instants import date_time_precision as _date_time_precision
from silly_kicks.ingest._instants import date_time_us as _date_time_us
from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text

__all__ = [
    "clock_us",
    "code",
    "count",
    "date_time_precision",
    "date_time_us",
    "day",
    "flag",
    "number",
    "real",
    "text",
]

_CLOCK = re.compile(r"(?:([0-9]+):([0-5][0-9])|([0-9]+)):([0-5][0-9])(?:\.([0-9]{1,6}))?")


def number(value: object) -> float | None:
    """A JSON number (not a JSON true or false) as a finite float.

    Examples:
        >>> number(2), number(None)
        (2.0, None)
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{value!r} is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value!r} is not a finite number")
    return number


def real(value: object) -> float | None:
    """A JSON number as a real.

    Examples:
        >>> real(-7.104), real(3), real(None)
        (-7.104, 3.0, None)
    """
    return number(value)


def count(value: object) -> int | None:
    """A whole number in any spelling that an id has (:func:`silly_kicks.ingest.ids.integer_id_text`).

    A JSON integer, a whole float below 2**53 in size (``8157.0``) and the text of an integer (``"25"``, ``"25.0"``)
    read as the integer. A float with a fraction, a NaN or an infinite float, a whole float of 2**53 or more in size, a
    text that is not an integer spelling (``"007"``, ``"2e3"``) and a JSON true or false do not read. One rule for a
    count and an id (C-368; DFL's ``_count`` reads its XML text by the same function).

    Examples:
        >>> count(4), count(8157.0), count("25"), count("25.0"), count(None)
        (4, 8157, 25, 25, None)
    """
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        raise ValueError(f"{value!r} is not a whole number")  # not a JSON value; the id reader reads it as missing
    try:
        whole = integer_id_text(value)
    except IdNotIntegerError as error:
        raise ValueError(f"{value!r} is not a whole number") from error
    return None if whole is None else int(whole)


def flag(value: object) -> bool | None:
    """A JSON true or false, or the integer 0 or 1 (GS ``home_team``).

    Examples:
        >>> flag(True), flag(0), flag(None)
        (True, False, None)
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{value!r} is not true or false")


def text(value: object) -> str | None:
    """A JSON text; an empty text is null.

    Examples:
        >>> text("Netherlands"), text(""), text(None)
        ('Netherlands', None, None)
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not text")
    return value or None


def code(value: object, domain: frozenset[str] | None = None) -> str | None:
    """A code given as text; with a domain, a value outside it does not read.

    Examples:
        >>> code("PA"), code("HIGH", frozenset({"LOW", "MEDIUM", "HIGH"}))
        ('PA', 'HIGH')
    """
    result = text(value)
    if result is not None and domain is not None and result not in domain:
        raise ValueError(f"{result!r} is not in {sorted(domain)}")
    return result


def day(value: object) -> date | None:
    """An ISO 8601 date, or the date part of an ISO 8601 date and time.

    Examples:
        >>> day("1976-01-01"), day("2022-12-03T15:00:00")
        (datetime.date(1976, 1, 1), datetime.date(2022, 12, 3))
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not a date")
    return date.fromisoformat(value[:10]) if len(value) > 10 and value[10] == "T" else date.fromisoformat(value)


def date_time_us(value: object) -> int | None:
    """An ISO 8601 date and time with no zone as whole µs since 1970-01-01T00:00, with no zone (the no-zone kind;
    :func:`silly_kicks.ingest._instants.read_date_time`). It serves the Gradient Sports event record stamps
    (``inserted_at``, ``updated_at``) and the StatsBomb match ``last_updated`` and ``last_updated_360`` (spec §3.0).

    Examples:
        >>> date_time_us("1970-01-01T00:01"), date_time_us(None)
        (60000000, None)
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not a date and time")
    return _date_time_us(value)


def date_time_precision(value: object) -> str | None:
    """The written precision of a date and time with no zone (:func:`silly_kicks.ingest._instants.date_time_precision`):
    ``"minute"``, ``"second"`` or ``"fraction_1"`` to ``"fraction_6"``, null where the field is null. It serves the
    StatsBomb match ``last_updated_precision`` and ``last_updated_360_precision`` (spec §3.0).

    Examples:
        >>> date_time_precision("2020-07-29T05:00"), date_time_precision("2025-02-20T11:41:45.243252")
        ('minute', 'fraction_6')
        >>> date_time_precision(None) is None
        True
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not a date and time")
    return _date_time_precision(value)


def clock_us(value: object) -> int | None:
    """A clock text as whole µs, read exactly (no float): ``H:MM:SS`` with hours of any digit count, or ``M:SS`` with
    minutes of any digit count (a match clock: ``107:17``); ``MM`` after hours and ``SS`` are 00 to 59, and seconds may
    carry 1 to 6 fraction digits. One reader serves each clock text of each JSON adapter: SkillCorner's tracking
    ``timestamp`` and a player's ``start_time``, StatsBomb's event ``timestamp``, the lineups position ``from`` and
    ``to``, the card ``time`` and the match ``kick_off`` (spec §3.0). It reads each form that the StatsBomb reader of
    S2 read, to the same value, and each held SkillCorner value (the SkillCorner reader of S2 also read 60 to 99 in
    ``MM`` and ``SS``; held 0, spec §3.0).

    Examples:
        >>> clock_us("00:45:00.10"), clock_us("01:29:26"), clock_us("12:03.5"), clock_us("107:17"), clock_us(None)
        (2700100000, 5366000000, 723500000, 6437000000, None)
    """
    if value is None:
        return None
    found = _CLOCK.fullmatch(value) if isinstance(value, str) else None
    if found is None:
        raise ValueError(f"{value!r} is not a clock text")
    hours, minutes, minutes_only, seconds, fraction = found.groups()
    whole_minutes = int(hours) * 60 + int(minutes) if hours is not None else int(minutes_only)
    return (whole_minutes * 60 + int(seconds)) * 1_000_000 + int((fraction or "").ljust(6, "0"))
