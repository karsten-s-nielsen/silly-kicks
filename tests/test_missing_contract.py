"""The reader's contract, form by form (ADR-141).

`float_values` is read-only on every path and on both pandas majors, and the caller's column keeps its own memory and
its own write flag. `numeric_key` and `by_number` are the caller's own Series on their numeric path and a new Series
elsewhere. `float_columns` and `with_values` are the caller's own table when nothing is read or left out, and a new
table elsewhere, on the caller's index. No form changes the caller's object.
"""

from __future__ import annotations

import contextlib
import inspect

import numpy as np
import pandas as pd
import pytest

from silly_kicks._missing import by_number, float_columns, float_values, numeric_key, with_values

_PATHS = {
    "float64": lambda: pd.Series([1.0, np.nan, 3.0]),
    "int64": lambda: pd.Series([1, 2, 3]),
    "Int64": lambda: pd.Series([1, None, 3], dtype="Int64"),
    "Float64": lambda: pd.Series([1.0, None, 3.0], dtype="Float64"),
    "object": lambda: pd.Series([1, None, "3"], dtype=object),
}


@pytest.mark.parametrize("path", list(_PATHS))
def test_float_values_is_read_only_and_leaves_the_column(path):
    column = _PATHS[path]()
    before = column.copy()
    got = float_values(column)
    assert got.dtype == np.float64
    assert not got.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        got[0] = 99.0
    pd.testing.assert_series_equal(column, before)


def test_the_float64_column_keeps_its_own_write_flag():
    column = pd.Series([1.0, 2.0])
    float_values(column)
    column.iloc[0] = 5.0
    assert column.tolist() == [5.0, 2.0]


def test_numeric_key_of_a_numeric_column_is_the_callers_series():
    column = pd.Series([3, 1, 2], index=[10, 11, 12], name="frame_id")
    assert numeric_key(column) is column


def test_numeric_key_of_text_is_a_new_series_that_shares_nothing_with_the_caller():
    column = pd.Series(["3", None, "2"], index=[10, 11, 12], name="frame_id")
    before = column.copy()
    got = numeric_key(column)
    assert got is not column
    assert got.index.equals(column.index)
    assert got.name == "frame_id"
    with contextlib.suppress(ValueError):  # pandas 2: the read-only memory refuses; pandas 3: the Series owns a copy
        got.iloc[0] = 99.0
    pd.testing.assert_series_equal(column, before)


def test_by_number_reads_the_frame_by_its_number_and_leaves_every_other_column():
    other = pd.Series(["b", "a"], name="team_id")
    assert by_number(other) is other
    frame = pd.Series(["10", "9"], name="frame_id")
    assert by_number(frame).tolist() == [10.0, 9.0]


def test_float_columns_returns_a_complete_table_as_it_is():
    table = pd.DataFrame({"time_seconds": [1.0, 2.0], "x": [1, 2]}, index=[5, 6])
    assert float_columns(table, "time_seconds") is table


def test_float_columns_reads_a_column_with_a_missing_value_into_a_new_table():
    table = pd.DataFrame({"time_seconds": pd.array([1, None], dtype="Int64"), "x": [1, 2]}, index=[6, 5])
    before = table.copy()
    got = float_columns(table, "time_seconds")
    assert got is not table
    assert got.index.tolist() == [6, 5]
    assert got["time_seconds"].dtype == np.float64
    assert got["x"].dtype == table["x"].dtype
    pd.testing.assert_frame_equal(table, before)


def test_with_values_returns_a_complete_table_as_it_is():
    table = pd.DataFrame({"period_id": [1.0, 2.0], "time_seconds": [1.0, 2.0]}, index=[5, 6])
    assert with_values(table, "period_id", "time_seconds", where="test") is table


def test_with_values_keeps_the_callers_labels_in_its_order_and_warns():
    table = pd.DataFrame(
        {"period_id": [1.0, np.nan, 2.0, 1.0], "time_seconds": [1.0, 2.0, np.nan, 4.0]}, index=[30, 10, 20, 0]
    )
    before = table.copy()
    with pytest.warns(UserWarning):
        got = with_values(table, "period_id", "time_seconds", where="test")
    assert got is not table
    assert got.index.tolist() == [30, 0]
    pd.testing.assert_frame_equal(table, before)


def test_the_count_warning_names_the_callers_line():
    # 4.3: the count names the line that calls the helper, not a line of the library
    table = pd.DataFrame({"period_id": [1.0, np.nan], "time_seconds": [1.0, 2.0]})
    frame = inspect.currentframe()
    assert frame is not None
    with pytest.warns(UserWarning, match="test: 1 row") as record:
        line = frame.f_lineno + 1
        with_values(table, "period_id", "time_seconds", where="test")
    assert (record[0].filename, record[0].lineno) == (__file__, line)
