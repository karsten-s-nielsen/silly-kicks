"""The one time rule of every provider (ADR-142, spec §5): the same reading on every supported Python. An instant states
its zone; a date and time with no zone is its own kind (spec §3.0)."""

from __future__ import annotations

from datetime import datetime

import pytest

from silly_kicks.ingest._instants import (
    DATE_TIME_PRECISIONS,
    date_time_precision,
    date_time_us,
    instant_us,
    read_date_time,
    read_instant,
)
from silly_kicks.ingest._json_values import date_time_precision as json_date_time_precision
from silly_kicks.ingest._json_values import date_time_us as json_date_time_us
from silly_kicks.ingest.dfl._values import _instant_us as dfl_instant_us
from silly_kicks.ingest.gradientsports._values import instant_us as gs_instant_us
from silly_kicks.ingest.gradientsports._values import kickoff_instant_us as gs_kickoff_instant_us
from tests.ingest._written_text import write_date_time


@pytest.mark.parametrize(
    ("text", "us"),
    [
        ("1970-01-01T00:00:01.5Z", 1_500_000),  # 1 fraction digit: 3.10's fromisoformat refuses it
        ("1970-01-01T00:00:01.12Z", 1_120_000),  # 2 digits: 3.10 refuses it
        ("1970-01-01T00:00:01.1234Z", 1_123_400),  # 4 digits: 3.10 refuses it
        ("1970-01-01T00:00:01.12345Z", 1_123_450),  # 5 digits: 3.10 refuses it
        ("1970-01-01T00:00:01.123456Z", 1_123_456),
        ("1970-01-01T01:00:01.5+01:00", 1_500_000),
        ("1970-01-01T00:00:01-00:30", 1_801_000_000),
        ("1970-01-01T23:59:01+23:59", 1_000_000),  # the largest offset: 23 h 59 min
    ],
)
def test_each_fraction_length_and_offset_reads_by_one_rule(text, us):
    assert instant_us(text) == us
    assert dfl_instant_us(text) == us  # DFL and GS read through the one rule
    assert gs_instant_us(text) == us


@pytest.mark.parametrize("text", ["1970-01-01T00:00:01.12", "1970-01-01T00:00:01.5", "1970-01-01T00:00:01"])
def test_only_the_gs_kick_off_reads_a_time_with_no_offset_as_utc(text):
    assert gs_kickoff_instant_us(text) == instant_us(f"{text}Z")
    for reader in (dfl_instant_us, gs_instant_us):  # every other instant reader needs the offset
        with pytest.raises(ValueError, match="does not read"):
            reader(text)


@pytest.mark.parametrize(
    "text",
    [
        "1970-01-01T00:00:01.1234567Z",
        "1970-01-01 00:00:01Z",
        "1970-01-01T00:00:01+0100",
        "1970-01-01T00:00:01+05:99",  # no offset has 99 minutes
        "1970-01-01T00:00:01+24:00",  # an offset is less than 24 h
        "1970-01-01",
        "",
    ],
)
def test_a_time_outside_the_rule_does_not_read_for_any_provider(text):
    with pytest.raises(ValueError, match="does not read"):
        read_instant(text, no_offset_is_utc=True)


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("2020-07-29T05:00", datetime(2020, 7, 29, 5, 0)),  # to the minute: ISO 8601 reduced precision, seconds 0
        ("2030-06-01T20:00:01", datetime(2030, 6, 1, 20, 0, 1)),  # the GS event record stamps
        ("2021-06-11T19:47:11.274", datetime(2021, 6, 11, 19, 47, 11, 274000)),
        ("2025-02-20T11:41:45.243252", datetime(2025, 2, 20, 11, 41, 45, 243252)),
        ("1970-01-01T00:00:01.5", datetime(1970, 1, 1, 0, 0, 1, 500000)),
    ],
)
def test_a_date_and_time_with_no_zone_reads_as_written(text, written):
    assert read_date_time(text) == written
    assert read_date_time(text).tzinfo is None
    us = (written - datetime(1970, 1, 1)) // (datetime(1970, 1, 1, 0, 0, 0, 1) - datetime(1970, 1, 1))
    assert date_time_us(text) == json_date_time_us(text) == us


@pytest.mark.parametrize(
    "text",
    [
        "2020-07-29T05:00Z",  # a stated zone: an instant, not this kind
        "2020-07-29T05:00:00+02:00",
        "2020-07-29T05:00:00.1234567",  # not a whole microsecond
        "2020-07-29T05:00:00.0000001",  # a 7th digit, though 0000001 would fit a microsecond field
        "2020-07-29T05:00.5",  # a fraction needs seconds
        "2020-07-29T05:00:60",
        "2020-07-29T24:00",
        "2020-07-29 05:00",
        "2020-07-29T05",
        "2020-07-29",
        "",
    ],
)
def test_a_date_and_time_outside_the_no_zone_form_does_not_read(text):
    with pytest.raises(ValueError):
        read_date_time(text)
    with pytest.raises(ValueError):
        date_time_precision(text)  # the precision refuses what the reading refuses


@pytest.mark.parametrize(
    ("text", "precision"),
    [
        ("2020-07-29T05:00", "minute"),
        ("2020-07-29T05:00:00", "second"),  # the same date and time as the line above, written to the second
        ("2030-06-01T20:00:01", "second"),
        ("2021-06-11T19:47:11.274", "fraction_3"),
        ("2021-06-11T19:47:11.274000", "fraction_6"),  # the same value as the line above, written with 6 digits
        ("2025-02-20T11:41:45.243252", "fraction_6"),
        ("1970-01-01T00:00:01.5", "fraction_1"),
        ("1970-01-01T00:00:01.50", "fraction_2"),
        ("1970-01-01T00:00:01.500", "fraction_3"),
        ("1970-01-01T00:00:01.0500", "fraction_4"),
        ("1970-01-01T00:00:01.00050", "fraction_5"),
    ],
)
def test_the_written_precision_of_a_date_and_time_with_no_zone_rebuilds_the_text(text, precision):
    assert date_time_precision(text) == json_date_time_precision(text) == precision
    assert precision in DATE_TIME_PRECISIONS
    assert write_date_time(read_date_time(text), precision) == text  # the value and the precision give the text back


def test_the_precision_domain_holds_each_written_form_and_a_null_field_has_none():
    assert DATE_TIME_PRECISIONS == ("minute", "second", *(f"fraction_{n}" for n in range(1, 7)))
    with pytest.raises(ValueError, match="is not one of"):
        write_date_time(read_date_time("2020-07-29T05:00"), "fraction")
    assert json_date_time_precision(None) is None
    with pytest.raises(ValueError, match="is not a date and time"):
        json_date_time_precision(1_596_000_000)


def test_a_json_date_and_time_that_is_not_text_does_not_read():
    assert json_date_time_us(None) is None
    with pytest.raises(ValueError, match="is not a date and time"):
        json_date_time_us(1_596_000_000)
