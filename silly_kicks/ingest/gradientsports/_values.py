"""The value readers of the Gradient Sports adapter: one JSON value read as its kind (ADR-142). The readers that
each JSON adapter shares are in :mod:`silly_kicks.ingest._json_values`; this module adds the GS spans and instants.
The GS event record stamps (``inserted_at``, ``updated_at``) are of the no-zone kind and read with the shared
:func:`~silly_kicks.ingest._json_values.date_time_us`.

Each reader returns ``None`` for a null and raises :class:`ValueError` for a value that does not read as its kind; the
map turns that into :class:`GradientsportsFileError`, which names the file, the record and the field.
"""

from __future__ import annotations

from silly_kicks.ingest._instants import instant_us as _instant_us
from silly_kicks.ingest._json_values import code, count, date_time_us, day, flag, real, text
from silly_kicks.ingest._json_values import number as _number

__all__ = [
    "code",
    "count",
    "date_time_us",
    "day",
    "flag",
    "instant_us",
    "kickoff_instant_us",
    "milliseconds_us",
    "minutes_us",
    "real",
    "seconds_us",
    "text",
]


def seconds_us(value: object) -> int | None:
    """A span given in seconds as whole µs (``rint``, off by at most 0.5 µs; §7.2).

    Examples:
        >>> seconds_us(3.169549), seconds_us(0.0000005), seconds_us(None)
        (3169549, 0, None)
    """
    number = _number(value)
    return None if number is None else round(number * 1_000_000)


def milliseconds_us(value: object) -> int | None:
    """A span given in ms as whole µs (``rint``).

    Examples:
        >>> milliseconds_us(179045.712)
        179045712
    """
    number = _number(value)
    return None if number is None else round(number * 1_000)


def minutes_us(value: object) -> int | None:
    """A span given in minutes as whole µs (``rint``).

    Examples:
        >>> minutes_us(46.6855666667)
        2801134000
    """
    number = _number(value)
    return None if number is None else round(number * 60_000_000)


def instant_us(value: object) -> int | None:
    """An ISO 8601 instant that states its offset, as µs since 1970-01-01 UTC, by the one time rule of every provider
    (:func:`silly_kicks.ingest._instants.read_instant`): the tracking ``generatedTime`` and ``smoothedTime``.

    Examples:
        >>> instant_us("1970-01-01T00:00:01.5Z")
        1500000
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not an instant")
    return _instant_us(value)


def kickoff_instant_us(value: object) -> int | None:
    """The metadata ``date`` (the kick-off) as µs since 1970-01-01 UTC. It is the one GS value that reads with no
    offset as UTC (``no_offset_is_utc``): the file writes no offset, and the kick-off hours of the 64 held World Cup
    2022 matches are the public kick-off times in UTC, not in Qatar time (spec §3.6). Each other GS value with no
    offset is of the no-zone kind (:func:`~silly_kicks.ingest._json_values.date_time_us`).

    Examples:
        >>> kickoff_instant_us("2022-12-18T15:00:00") == instant_us("2022-12-18T15:00:00Z")
        True
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not an instant")
    return _instant_us(value, no_offset_is_utc=True)
