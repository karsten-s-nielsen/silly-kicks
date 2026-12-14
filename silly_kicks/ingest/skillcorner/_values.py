"""The value readers of the SkillCorner adapter: one value read as its kind (ADR-142). The readers that each JSON
adapter shares are in :mod:`silly_kicks.ingest._json_values` (the clock texts among them); this module adds the
period names and the instants.

Each reader returns ``None`` for a null and raises :class:`ValueError` for a value that does not read as its kind.
"""

from __future__ import annotations

import re

from silly_kicks.ingest._instants import instant_us as _instant_us
from silly_kicks.ingest._json_values import clock_us, code, count, day, flag, real, text

__all__ = ["clock_us", "code", "count", "day", "flag", "instant_us", "period_name", "real", "text"]

_PERIOD_NAME = re.compile(r"period_([1-9])")


def period_name(value: object) -> int | None:
    """A period given by name (``period_2`` in ``playing_time``) as its number.

    Examples:
        >>> period_name("period_2"), period_name(None)
        (2, None)
    """
    if value is None:
        return None
    match = _PERIOD_NAME.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"{value!r} is not a period name")
    return int(match.group(1))


def instant_us(value: object) -> int | None:
    """An ISO 8601 instant with its offset as µs since 1970-01-01 UTC, by the one time rule of every provider
    (:func:`silly_kicks.ingest._instants.read_instant`; each held SkillCorner instant ends in ``Z``).

    Examples:
        >>> instant_us("1970-01-01T00:00:01.072753Z")
        1072753
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not an instant")
    return _instant_us(value)
