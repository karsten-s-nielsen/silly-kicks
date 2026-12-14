"""The text of a date and time with no zone as it was written, rebuilt from its value and its written precision.

The owner's decision of 2026-12-13 keeps the written precision of the StatsBomb ``last_updated`` fields beside the
value. This inverse of ``read_date_time`` with ``date_time_precision`` lets the tests show that the two columns give
the text back for each written form. No library code calls it, so it lives with the tests.
"""

from __future__ import annotations

from datetime import datetime

from silly_kicks.ingest._instants import DATE_TIME_PRECISIONS


def write_date_time(value: datetime, precision: str) -> str:
    """The text as written, by the ISO 8601 form alone (it shares no code with the reader).

    ``write_date_time(read_date_time(t), date_time_precision(t)) == t`` for each text that reads.
    """
    if precision not in DATE_TIME_PRECISIONS:
        raise ValueError(f"precision {precision!r} is not one of {DATE_TIME_PRECISIONS}")
    text = f"{value:%Y-%m-%dT%H:%M}"
    if precision == "minute":
        return text
    text += f":{value:%S}"
    if precision == "second":
        return text
    return f"{text}.{value.microsecond:06d}"[: len(text) + 1 + int(precision.removeprefix("fraction_"))]
