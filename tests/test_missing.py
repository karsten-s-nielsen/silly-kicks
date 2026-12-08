"""The missing-value reader (``silly_kicks._missing.float_values``): one reading of a period or time column (ADR-141).

The library's private modules are outside CI's doctest step (``--ignore-glob="*/_[!_]*.py"``), so these cases hold the
reader's semantics here. Each test names, in its docstring, the production change that makes it fail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks._missing import float_values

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
