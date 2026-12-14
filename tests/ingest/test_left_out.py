"""T6 (the generic part): the ``left_out`` table and the ``IngestReport`` counts (ADR-142)."""

from __future__ import annotations

import json

import pytest

from silly_kicks.ingest import IngestReport, LeftOutRows, assert_key, assert_schema
from silly_kicks.ingest.schema import LEFT_OUT


def test_a_left_out_record_keeps_each_field_as_json_text():
    rows = LeftOutRows("3833")
    record = {
        "gameEventId": 6543671,
        "gameEventType": "G",
        "eventTime": 0.0,
        "period": 0,
        "name": "Mådé",
    }  # made text, not ASCII
    rows.add("gradientsports_events", "period_outside_domain", 41, record)
    table = rows.table()
    assert_schema(table, LEFT_OUT)
    assert_key(table, LEFT_OUT)
    (row,) = table.to_pylist()
    assert row["game_id"] == "3833"
    assert row["record_index"] == 41
    assert json.loads(row["record"]) == record


def test_a_source_text_record_is_a_json_string_of_the_text():
    rows = LeftOutRows("DFL-MAT-J03WOH")
    rows.add("dfl_events", "no_time", 3, '<Event EventId="1"/>')
    (text,) = rows.table().column("record").to_pylist()
    assert json.loads(text) == '<Event EventId="1"/>'


def test_each_record_is_strict_json_with_nan_as_null_and_numpy_as_python():
    import numpy as np

    rows = LeftOutRows("g")
    rows.add(
        "sc_tracking",
        "no_period",
        0,
        {"x": float("nan"), "n": np.int64(5), "b": np.bool_(True), "l": [np.float64(1.5)]},
    )
    (text,) = rows.table().column("record").to_pylist()
    strict = json.loads(text, parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))
    assert strict == {"x": None, "n": 5, "b": True, "l": [1.5]}


@pytest.mark.parametrize("value", [float("inf"), b"1", object()])
def test_a_value_with_no_json_form_is_refused(value):
    with pytest.raises(TypeError):
        LeftOutRows("g").add("f", "no_time", 0, {"v": value})


def test_a_record_key_that_is_not_text_is_refused():
    with pytest.raises(TypeError):
        LeftOutRows("g").add("f", "no_time", 0, {1: "a"})  # type: ignore[arg-type]  # the refused case


def test_the_counts_are_per_reason():
    rows = LeftOutRows("g")
    rows.add("sc_tracking", "no_period", 0, {"frame": 1})
    rows.add("sc_tracking", "no_period", 1, {"frame": 2})
    rows.add("sc_events", "id_not_integer", 0, {"player_id": 7.5})
    assert rows.counts() == {"no_period": 2, "id_not_integer": 1}


def test_an_unknown_reason_and_a_repeated_record_are_refused():
    rows = LeftOutRows("g")
    with pytest.raises(ValueError, match="reason"):
        rows.add("f", "no_reason", 0, {})
    rows.add("f", "no_time", 0, {})
    with pytest.raises(ValueError, match="twice"):
        rows.add("f", "no_period", 0, {})


def test_an_empty_left_out_table_has_the_declared_schema():
    assert_schema(LeftOutRows("g").table(), LEFT_OUT)


def test_the_report_is_frozen_and_its_counts_are_read_only():
    report = IngestReport(
        records_read=10,
        rows_written={"events": 9},
        left_out={"no_time": 1},
        undeclared_qualifier_ids={"999": 2},
    )
    with pytest.raises(AttributeError):
        report.records_read = 11  # type: ignore[misc]
    with pytest.raises(TypeError):
        report.left_out["no_time"] = 2  # type: ignore[index]
    assert report.undeclared_qualifier_ids == {"999": 2}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"records_read": -1},
        {"records_read": 1, "left_out": {"lost": 1}},
        {"records_read": 1, "rows_written": {"events": -1}},
        {"records_read": 1, "undeclared_qualifier_ids": {"1": True}},
        {"records_read": 1, "unchecked_periods": -1},
        {"records_read": 1, "unoriented_periods": -1},
        {"records_read": 1, "unoriented_periods": True},
    ],
)
def test_the_report_refuses_a_count_that_is_not_a_count_and_an_unknown_reason(kwargs):
    with pytest.raises(ValueError):
        IngestReport(**kwargs)


def test_extend_refuses_a_record_left_out_twice_and_rows_of_another_match():
    first, later = LeftOutRows("g"), LeftOutRows("g")
    first.add("events", "no_time", 3, {})
    later.add("events", "no_period", 3, {})
    with pytest.raises(ValueError, match="record 3 of events is left out twice"):
        first.extend(later)
    with pytest.raises(ValueError, match="are not rows of match"):
        first.extend(LeftOutRows("h"))
    later_ok = LeftOutRows("g")
    later_ok.add("events", "no_period", 4, {})
    first.extend(later_ok)
    assert first.table().column("record_index").to_pylist() == [3, 4]
