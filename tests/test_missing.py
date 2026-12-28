"""The missing-value reader (``silly_kicks._missing``): one reading of a period or time value (ADR-141).

The library's private modules are outside CI's doctest step (``--ignore-glob="*/_[!_]*.py"``), so these cases hold the
reader's semantics here. Each test names, in its docstring, the production change that makes it fail.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from silly_kicks._missing import (
    agreed,
    float_columns,
    float_value,
    float_values,
    frame_is_incomplete,
    frame_key,
    frame_time,
    in_incomplete_group,
    in_the_middle,
    missing_rows,
    possession_ends,
    possession_readings,
    scan_rows,
    time_range,
)

SPELLINGS = {
    "float-nan": pd.Series([1.0, np.nan, 3.0], dtype="float64"),
    "object-none": pd.Series([1.0, None, 3.0], dtype=object),
    "object-nan": pd.Series([1.0, np.nan, 3.0], dtype=object),
    "Int64-na": pd.Series(pd.array([1, pd.NA, 3], dtype="Int64")),
    "Float64-na": pd.Series(pd.array([1.0, pd.NA, 3.0], dtype="Float64")),
    "object-pdna": pd.Series([1.0, pd.NA, 3.0], dtype=object),
}


@pytest.mark.parametrize("column", list(SPELLINGS.values()), ids=list(SPELLINGS))
def test_each_missing_spelling_reads_as_nan(column):
    """Fails when a spelling of a missing value is read as a number or raises (a reader that drops one spelling)."""
    got = float_values(column)
    assert got.dtype == np.float64
    assert np.isnan(got[1])
    assert got[0] == 1.0
    assert got[2] == 3.0


@pytest.mark.parametrize(
    "column",
    [
        pd.Series([1, 2, 3], dtype="int64"),
        pd.Series([1.0, 2.0, 3.0], dtype="float64"),
        pd.Series([1, 2.0, 3], dtype=object),
    ],
    ids=["int64", "float64", "numeric-object"],
)
def test_present_values_read_as_floats(column):
    """Fails when a present value changes as it is read (a reader that rounds, casts to int or reorders)."""
    np.testing.assert_array_equal(float_values(column), np.array([1.0, 2.0, 3.0]))


def test_a_text_value_raises():
    """Fails when a present value that is not numeric is read as NaN instead of raising as on 4.153.0 (ValueError)."""
    with pytest.raises(ValueError):
        float_values(pd.Series(["1", "x"], dtype=object))


def test_a_float64_column_comes_back_equal():
    """Fails when the float64 path changes a value (a reader that copies through another dtype)."""
    column = pd.Series([0.1, -2.5, np.nan, 1e300], dtype="float64")
    np.testing.assert_array_equal(float_values(column), column.to_numpy())


def test_an_empty_column_gives_an_empty_array():
    """Fails when the empty case raises or returns another dtype."""
    got = float_values(pd.Series([], dtype=object))
    assert got.shape == (0,)
    assert got.dtype == np.float64


@pytest.mark.parametrize(
    "column",
    [
        pd.Series([1, 2, 3], dtype="int64"),
        pd.Series([1.0, 2.0, np.nan], dtype="float64"),
        pd.Series([1.0, 2.5, np.nan], dtype="float32"),  # the tracking frames' storage
        pd.Series(pd.array([1, pd.NA, 3], dtype="Int64")),
    ],
    ids=["int64", "float64", "float32", "Int64"],
)
def test_a_numeric_column_takes_no_object_path(column, monkeypatch):
    """Fails when a numeric column goes through the object conversion (the slow path that the corner index pays for)."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("the object path ran for a numeric column")

    monkeypatch.setattr(pd, "to_numeric", refuse)
    original = pd.Series.astype

    def astype(self, dtype, *args, **kwargs):
        if dtype is object or dtype == "object":
            raise AssertionError("the object path ran for a numeric column")
        return original(self, dtype, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "astype", astype)
    got = float_values(column)
    assert got.dtype == np.float64
    assert got[0] == 1.0


@pytest.mark.parametrize("column", list(SPELLINGS.values()), ids=list(SPELLINGS))
def test_the_scalar_form_reads_each_value_as_the_column_form(column):
    """Fails when the scalar form reads a value otherwise than the column form (a second rule beside the reader)."""
    np.testing.assert_array_equal(np.array([float_value(v) for v in column]), float_values(column))


@pytest.mark.parametrize("value", [2, np.int64(2), np.float32(2.0), "2"], ids=["int", "int64", "float32", "text"])
def test_the_scalar_form_gives_a_python_float(value):
    """Fails when a present value, or numeric text, comes back as another type or value than the float 2.0."""
    got = float_value(value)
    assert type(got) is float
    assert got == 2.0


def test_the_scalar_form_raises_for_a_text_value():
    """Fails when the scalar form reads a present value that is not numeric as NaN (the column form raises)."""
    with pytest.raises(ValueError):
        float_value("x")


#: The shortest text of a float64 (``repr``), each read back as that float64 by Python's ``float``. Under pandas 2.3.3
#: ``pd.to_numeric`` reads the first one as 28.627, one unit off in the last place.
REPR_TEXTS = ["28.627000000000002", "0.30000000000000004", "2700.0000000000005", "1e-07", "45.0"]


@pytest.mark.parametrize("text", REPR_TEXTS)
def test_numeric_text_reads_as_the_float_that_it_spells(text):
    """Fails when the reader reads numeric text other than as Python's ``float`` reads it, on either pandas major
    (a reader through ``pd.to_numeric``, which under pandas 2 can miss the last place): one text, one float."""
    assert float_values(pd.Series([text, None], dtype=object))[0] == float(text)
    assert float_value(text) == float(text)


def test_the_text_minus_zero_reads_as_negative_zero():
    """Fails when the text ``"-0"`` reads as +0.0, as ``pd.to_numeric`` reads it. Python's ``float`` reads -0.0: a
    visible change of the exact read (ADR-141), whose sign shows in ``repr`` and in ``np.signbit``."""
    assert np.signbit(float_values(pd.Series(["-0", None], dtype=object))[0])
    assert np.signbit(float_value("-0"))


@pytest.mark.parametrize(("text", "number"), [("", np.nan), (" 1 ", 1.0), ("+1", 1.0), ("1e3", 1000.0)])
def test_the_exact_read_keeps_the_text_that_pandas_reads(text, number):
    """Fails when the exact read changes which text is numeric: ``pd.to_numeric`` reads each of these (the empty text
    as missing), and a reader through ``astype`` alone refuses the empty text."""
    np.testing.assert_array_equal(float_values(pd.Series([text], dtype=object)), np.array([number]))
    np.testing.assert_array_equal(np.array([float_value(text)]), np.array([number]))


@pytest.mark.parametrize("text", ["1_000", "\u0661", "nan"])
def test_the_exact_read_refuses_the_text_that_pandas_refuses(text):
    """Fails when the exact read accepts text that ``pd.to_numeric`` refuses (Python's ``float`` reads each)."""
    with pytest.raises(ValueError):
        float_values(pd.Series([text], dtype=object))
    with pytest.raises(ValueError):
        float_value(text)


@pytest.mark.parametrize("column", list(SPELLINGS.values()), ids=list(SPELLINGS))
def test_the_table_form_reads_each_column_that_holds_a_missing_value(column):
    """Fails when the table form leaves a missing spelling in a named column, reads a column that it was not asked
    to read, or writes into the caller's table (the result is a new table)."""
    table = pd.DataFrame({"period_id": column, "other": column})
    before = table.copy()
    got = float_columns(table, "period_id", "time_seconds")  # the table holds no time column: that is no error
    assert got is not table
    assert got["period_id"].dtype == np.float64
    np.testing.assert_array_equal(got["period_id"].to_numpy(), float_values(column))
    assert got["other"].dtype == column.dtype
    pd.testing.assert_frame_equal(table, before)


def test_the_table_form_returns_a_complete_table_as_it_is():
    """Fails when the table form changes a column that holds no missing value (a complete input must not change)."""
    table = pd.DataFrame({"period_id": pd.Series([1, 2], dtype="int64"), "time_seconds": pd.Series(["1", "2.5"])})
    assert float_columns(table, "period_id", "time_seconds") is table


@pytest.mark.parametrize(
    "period", [s.iloc[[1, 0, 0]].reset_index(drop=True) for s in SPELLINGS.values()], ids=list(SPELLINGS)
)
def test_the_frame_key_reads_the_period_from_any_row_that_holds_it(period):
    """Fails when the frame key reads the frame's first row: a row with no period takes the frame's period away."""
    assert pd.isna(period.iloc[0])  # non-vacuity: the first row misses the period
    assert frame_key(pd.DataFrame({"game_id": ["g1"] * 3, "period_id": period}), "f") == ("g1", 1.0)


def test_the_frame_key_gives_none_for_a_value_that_no_row_holds():
    """Fails when a frame with no period gets one (a guessed or a default period)."""
    frame = pd.DataFrame({"game_id": ["g1", "g1"], "period_id": [np.nan, np.nan]})
    assert frame_key(frame, "f") == ("g1", None)
    assert frame_key(frame.iloc[:0], "f") == (None, None)


def test_the_frame_key_reads_one_game_spelled_two_ways_as_one_game():
    """Fails when the frame key compares raw game ids: ``366`` and ``"366"`` are one game (ADR-019), not two."""
    frame = pd.DataFrame({"game_id": pd.Series([366, "366", 366], dtype=object), "period_id": [1, 1, 1]})
    assert frame_key(frame, "f") == (366, 1)
    with pytest.raises(ValueError, match=r"^f expects ONE frame; got game_ids=\['366', '367'\]"):
        frame_key(frame.assign(game_id=pd.Series([366, "367", 366], dtype=object)), "f")


def test_the_frame_key_reads_one_period_spelled_two_ways_as_one_period():
    """Fails when the frame key compares raw periods: ``1``, ``"1"`` and ``1.0`` are one period (numeric text is a
    spelling of its number, ADR-141), so the frame is no slice of two periods."""
    frame = pd.DataFrame({"game_id": ["g1"] * 3, "period_id": pd.Series([1, "1", 1.0], dtype=object)})
    assert frame_key(frame, "f") == ("g1", 1)


def test_the_frame_key_refuses_a_slice_of_two_periods():
    """Fails when the frame key answers for one period of a slice that holds two."""
    frame = pd.DataFrame({"game_id": ["g1", "g1"], "period_id": [1, 2]})
    refused = r"^lane_control expects ONE frame; got game_ids=\['g1'\] period_ids=\['1', '2'\]"
    with pytest.raises(ValueError, match=refused):
        frame_key(frame, "lane_control")


def test_the_frame_time_is_the_first_time_that_a_row_holds():
    """Fails when the frame time reads the first row: NaN for a frame whose first row misses its time."""
    assert frame_time(np.array([np.nan, 98.0, 98.0])) == 98.0
    assert np.isnan(frame_time(np.array([np.nan, np.nan])))


def _feed() -> pd.DataFrame:
    """Two games of five actions; the third action of game 1 and the last of game 2 have no time."""
    return pd.DataFrame(
        {
            "game_id": [1] * 5 + [2] * 5,
            "period_id": [1] * 10,
            "time_seconds": [0.0, 10.0, np.nan, 30.0, 40.0, 0.0, 10.0, 20.0, 30.0, np.nan],
            "action_id": list(range(5)) * 2,
        }
    )


def test_an_incomplete_group_marks_each_of_its_rows():
    """Fails when the mask marks only the row with no position, or a group that holds none."""
    table = pd.DataFrame(
        {
            "frame_id": [1, 1, 1, 2, 2],
            "team_id": ["a", "a", "b", "a", "a"],
            "x": [1.0, np.nan, 3.0, 4.0, 5.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    assert in_incomplete_group(table, ["frame_id", "team_id"], "x").tolist() == [True, True, False, False, False]
    assert in_incomplete_group(table, ["frame_id"], "x").tolist() == [True, True, True, False, False]


@pytest.mark.parametrize("missing", [np.nan, None, pd.NA])
def test_each_missing_spelling_makes_a_group_incomplete(missing):
    """Fails when one spelling of a missing value is read as a position."""
    table = pd.DataFrame({"frame_id": [1, 1, 2], "x": pd.Series([1.0, missing, 3.0], dtype=object)})
    assert in_incomplete_group(table, ["frame_id"], "x").tolist() == [True, True, False]


def test_a_complete_table_and_an_empty_table_have_no_incomplete_group():
    """Fails when a complete table marks a row, or an empty table raises."""
    table = pd.DataFrame({"frame_id": [1, 2], "x": [1.0, 2.0]})
    assert not in_incomplete_group(table, ["frame_id"], "x").any()
    assert in_incomplete_group(table.iloc[:0], ["frame_id"], "x").tolist() == []


MORE_SPELLINGS = {
    **SPELLINGS,
    "float32-nan": pd.Series([1.0, np.nan, 3.0], dtype="float32"),
    "category-nan": pd.Series(pd.Categorical(["a", None, "c"])),
    "datetime-nat": pd.Series([pd.Timestamp("2026-01-01"), pd.NaT, pd.Timestamp("2026-01-03")]),
    "text-none": pd.Series(["a", None, "c"], dtype=object),
    "string-na": pd.Series(["a", None, "c"], dtype="string"),
}


@pytest.mark.parametrize("name", list(MORE_SPELLINGS))
def test_missing_rows_reads_each_spelling_as_the_frame_form(name):
    """Fails when the column form reads a spelling or a dtype other than as ``isna().any(axis=1)`` of the columns."""
    column = MORE_SPELLINGS[name]
    other = pd.Series([np.nan, 2.0, 3.0], dtype="float64")
    table = pd.DataFrame({"a": column, "b": other, "c": column.iloc[::-1].to_numpy()})
    for columns in (("a",), ("b",), ("a", "b"), ("a", "b", "c")):
        expected = table[list(columns)].isna().any(axis=1).to_numpy()
        found = missing_rows(table, *columns)
        assert found.dtype == bool
        assert found.tolist() == expected.tolist(), columns
    assert missing_rows(table, "a").tolist() == [False, True, False]  # non-vacuity: the spelling is read as missing


def test_missing_rows_reads_a_masked_float_by_its_mask_only():
    """Fails when a NaN that is not ``pd.NA`` in a ``Float64`` column reads as missing: the frame form read only the
    mask there, and ``missing_rows`` keeps that reading (the column form must change no caller's rows).

    The NaN is built with its mask by the ``FloatingArray`` constructor, which holds it on both pandas majors. A 0/0 in
    a ``Float64`` column holds it on pandas 2 only (pandas 3 stores ``pd.NA``), so that column is checked only for
    equality with the frame form, on each major."""
    column = pd.Series(pd.arrays.FloatingArray(np.array([1.0, np.nan, np.nan]), np.array([False, False, True])))
    middle = column.to_numpy(dtype=object)[1]
    assert middle is not pd.NA and np.isnan(middle)  # non-vacuity: the middle value is a NaN, not pd.NA
    table = pd.DataFrame({"a": column})
    assert missing_rows(table, "a").tolist() == table[["a"]].isna().any(axis=1).tolist() == [False, False, True]
    values = pd.Series(pd.array([1.0, 0.0, None], dtype="Float64"))
    divided = pd.DataFrame({"a": values / values.where(values != 1.0, 1.0)})  # 1/1, 0/0, NA
    assert missing_rows(divided, "a").tolist() == divided[["a"]].isna().any(axis=1).tolist()


def test_missing_rows_reads_each_column_of_a_repeated_label():
    """Fails when a label held by two columns raises or reads only one of them, as the frame form read both."""
    table = pd.DataFrame([[1.0, np.nan], [np.nan, 2.0], [3.0, 4.0]], columns=["x", "x"])
    assert missing_rows(table, "x").tolist() == [True, True, False]


def _two_ball_frame(first_ball: tuple[float, float], second_ball: tuple[float, float]) -> pd.DataFrame:
    """Two complete player rows, then two ball rows: the first ball row at ``first_ball``, the second at
    ``second_ball``."""
    return pd.DataFrame(
        {
            "is_ball": [False, False, True, True],
            "x": [10.0, 20.0, first_ball[0], second_ball[0]],
            "y": [30.0, 40.0, first_ball[1], second_ball[1]],
            "vx": [0.0, 0.0, 0.0, 0.0],
            "vy": [0.0, 0.0, 0.0, 0.0],
        }
    )


@pytest.mark.parametrize(
    ("first_ball", "second_ball", "incomplete"),
    [
        ((50.0, 34.0), (np.nan, np.nan), False),  # a blank second ball row: fails a last-row or any-row rule
        ((np.nan, np.nan), (50.0, 34.0), True),  # a blank first ball row: fails a last-row or no-ball rule
        ((50.0, np.nan), (50.0, 34.0), True),  # one coordinate is enough
    ],
)
def test_frame_is_incomplete_reads_only_the_first_ball_row(first_ball, second_ball, incomplete):
    """The ball the methods read is the first ball row, so only its position counts, and only for a method that
    reads the ball when the caller gives no ball position (the territorial-defence call shape)."""
    frame = _two_ball_frame(first_ball, second_ball)
    assert frame_is_incomplete(frame, reads_velocity=True, reads_ball=True, ball_position=None) is incomplete
    assert frame_is_incomplete(frame, reads_velocity=True, reads_ball=True, ball_position=(50.0, 34.0)) is False
    assert frame_is_incomplete(frame, reads_velocity=True, reads_ball=False, ball_position=None) is False


def test_missing_rows_of_an_empty_table_is_empty_and_a_lost_column_raises():
    """Fails when an empty table raises, or a column the table does not hold reads as complete."""
    table = pd.DataFrame({"x": pd.Series([], dtype="float64")})
    assert missing_rows(table, "x").tolist() == []
    with pytest.raises(KeyError):
        missing_rows(table, "y")


# ---- the range of an action with no time -------------------------------------------------------------------------

INF = float("inf")


def _timed(*times: float | None, **columns: Any) -> pd.DataFrame:
    """One period of one game: the rows in ``action_id`` order with these times. ``columns`` replaces a column."""
    table = pd.DataFrame({"game_id": 7, "period_id": 1, "action_id": range(len(times)), "time_seconds": times})
    return table.assign(time_seconds=table["time_seconds"].astype("float64"), **columns)


_RANGES = {
    "between two rows": (_timed(10.0, None, 40.0), [(10.0, 10.0), (10.0, 40.0), (40.0, 40.0)]),
    "two in one gap": (_timed(10.0, None, None, 40.0), [(10.0, 10.0), (10.0, 40.0), (10.0, 40.0), (40.0, 40.0)]),
    "the first row": (_timed(None, 40.0), [(0.0, 40.0), (40.0, 40.0)]),
    "the first row before a time below 0": (_timed(None, -2.0, 5.0), [(-2.0, -2.0), (-2.0, -2.0), (5.0, 5.0)]),
    "the last row": (_timed(10.0, None), [(10.0, 10.0), (10.0, INF)]),
    "a period with no time": (_timed(None, None), [(0.0, INF), (0.0, INF)]),
    "each period alone": (
        _timed(10.0, None, None, 5.0, period_id=[1, 1, 2, 2]),
        [(10.0, 10.0), (10.0, INF), (0.0, 5.0), (5.0, 5.0)],
    ),
    "a game in two spellings": (
        _timed(10.0, None, None, 5.0, None, 9.0, game_id=[7, "7", 8, "8", 7, 8], action_id=[0, 1, 0, 1, 2, 2]),
        [(10.0, 10.0), (10.0, INF), (0.0, 5.0), (5.0, 5.0), (10.0, INF), (9.0, 9.0)],
    ),
    "a repeated index": (
        _timed(10.0, None, 40.0).set_axis([3, 3, 3]),
        [(10.0, 10.0), (10.0, 40.0), (40.0, 40.0)],
    ),
    "rows out of their order": (
        _timed(40.0, None, 10.0, action_id=[2, 1, 0]),
        [(40.0, 40.0), (10.0, 40.0), (10.0, 10.0)],
    ),
    "a time that is a limit": (
        _timed(10.0, 20.0, None, 40.0, time_source=["native", "reception", None, "native"]),
        [(10.0, 10.0), (20.0, 20.0), (20.0, 40.0), (40.0, 40.0)],
    ),
    "no action id": (
        _timed(10.0, None, 40.0).drop(columns="action_id"),
        [(10.0, 10.0), (10.0, 40.0), (40.0, 40.0)],
    ),
    "no missing time": (_timed(10.0, 40.0), [(10.0, 10.0), (40.0, 40.0)]),
}


@pytest.mark.parametrize("case", list(_RANGES))
def test_time_range(case):
    """Fails when an action with no time takes a limit from another row than its neighbours in its own period, or when
    an open end is a number."""
    table, want = _RANGES[case]
    before = table.copy(deep=True)
    first, last = time_range(table)
    assert list(zip(first.tolist(), last.tolist(), strict=True)) == want
    pd.testing.assert_frame_equal(table, before)


def test_ids_that_do_not_run_in_time_keep_the_limits_in_their_order():
    """The ids run against the time. Fails when the earliest second comes after the latest one: the neighbours are the
    ones of the library's order, where the row stands beside the row before it by ``action_id``."""
    table = _timed(50.0, None, 20.0, 30.0)
    first, last = time_range(table)
    assert (first <= last).all()
    assert (first[1], last[1]) == (50.0, INF)


def test_a_row_with_no_period_has_no_range():
    """Fails when a row of no period takes the times of other rows of no period. A row with a time keeps it."""
    first, last = time_range(_timed(10.0, None, 40.0, period_id=pd.array([None, None, 1], dtype="Int64")))
    np.testing.assert_array_equal(first, [10.0, np.nan, 40.0])
    np.testing.assert_array_equal(last, [10.0, np.nan, 40.0])


def test_a_table_of_one_game_or_one_period_has_its_ranges():
    """The labels take a table with none of the two columns."""
    first, last = time_range(_timed(10.0, None, 40.0).drop(columns=["game_id", "period_id"]))
    assert (first.tolist(), last.tolist()) == ([10.0, 10.0, 40.0], [10.0, 40.0, 40.0])


def test_the_rows_of_a_scan_stand_in_the_order_of_their_ranges():
    """Fails when an action with no time stands at the end of its period, or when two games mix."""
    table = _timed(None, 50.0, 20.0, 20.0, 5.0).assign(action_id=[2, 3, 1, 0, 0], game_id=[7, 7, 7, 7, 8])
    assert scan_rows(table, time_range(table)[0]).tolist() == [3, 2, 0, 1, 4]
    assert scan_rows(table.drop(columns="action_id"), np.arange(5.0)[::-1]).tolist() == [3, 2, 1, 0, 4]


_AGREED = {
    "float": ([1.5, 2.5, np.nan, np.nan], [1.5, 3.5, np.nan, 4.0], "float64", "float64"),
    "int": ([1, 2, 3, 4], [1, 5, 3, 6], "int64", "Int64"),
    "bool": ([True, False, True, False], [True, True, True, True], "bool", "boolean"),
    "text": (["a", "b", None, None], ["a", "c", None, "d"], object, object),
    "text with pd.NA": (["a", "b", pd.NA, pd.NA], ["a", "c", pd.NA, "d"], object, object),
    "string": (["a", "b", None, None], ["a", "c", None, "d"], "string", "string"),
    "Int64": ([1, 2, None, None], [1, 5, None, 6], "Int64", "Int64"),
    "boolean": ([True, False, None, None], [True, True, None, True], "boolean", "boolean"),
}


@pytest.mark.parametrize("case", list(_AGREED))
def test_agreed_keeps_the_values_that_are_equal(case):
    """Fails when a value that differs is kept, when two missing values read as a difference, or when an int turns
    into a float."""
    one, two, dtype, want_dtype = _AGREED[case]
    index = [4, 4, 5, 6]
    first, second = pd.Series(one, index, dtype=dtype, name="v"), pd.Series(two, index, dtype=dtype, name="v")
    got = agreed(first, second)
    assert got.isna().tolist() == [False, True, pd.isna(one[2]), True]
    assert got.iloc[0] == one[0]
    assert (got.dtype, got.name, got.index.tolist()) == (want_dtype, "v", index)


@pytest.mark.parametrize("case", list(_AGREED))
def test_agreed_with_no_difference_gives_the_first_as_it_is(case):
    """Fails when a table with nothing open gets another dtype, or when two missing values read as a difference."""
    one, _, dtype, _ = _AGREED[case]
    first = pd.Series(one, dtype=dtype, name="v")
    assert agreed(first, first.copy()) is first


def test_an_action_with_no_time_stands_in_the_middle_of_its_range():
    """Fails when a row with a time moves, when an open end is read as a number, or when a match with no time at all
    gets one: such a match has no possession (``add_possessions``)."""
    table = _timed(None, 4.0, None, None, 10.0, None, None, None, game_id=[7] * 6 + [8] * 2)
    got = in_the_middle(table)["time_seconds"].tolist()
    np.testing.assert_array_equal(got, [2.0, 4.0, 7.0, 7.0, 10.0, 10.0, np.nan, np.nan])
    whole = _timed(4.0, 10.0)
    assert in_the_middle(whole) is whole


def test_a_row_with_no_period_is_in_no_reading_of_a_possession():
    """The row with no number and a period has one in each reading."""
    readings = possession_readings(_timed(0.0, None, 9.0, period_id=[1, 1, np.nan], possession_id=[0.0, None, None]))
    assert readings is not None
    assert [numbers.isna().tolist() for numbers in readings] == [[False, False, True]] * 3


def test_a_possession_can_end_before_after_or_between_two_rows_with_no_number():
    """Fails when the possession of the first row cannot end right after it. Each of the two rows in the middle can end
    a possession of its own, and it can belong to the one of the last row."""
    first, last = possession_ends(_timed(0.0, None, None, 30.0, possession_id=[0.0, None, None, 1.0]))
    assert (first.tolist(), last.tolist()) == ([1, 2, 3, 4], [3, 4, 4, 4])
