"""The flag seam (``silly_kicks._flags._flag``): one reading of ``is_ball`` / ``is_goalkeeper`` for every input class.

The library's private modules are outside CI's doctest step (``--ignore-glob="*/_[!_]*.py"``), so these cases hold the
seam's semantics here.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from silly_kicks._flags import _flag

BOOL = [True, False, True, False]


@pytest.mark.parametrize(
    "column",
    [
        pd.Series(BOOL, dtype=bool),
        pd.Series([True, None, True, None], dtype=object),
        pd.Series([True, np.nan, True, np.nan], dtype=object),
        pd.Series(pd.array([True, pd.NA, True, pd.NA], dtype="boolean")),
        pd.Series([1.0, np.nan, 1.0, np.nan], dtype="float64"),
        pd.Series(["True", "False", "true", " FALSE "], dtype=object),
        pd.Series(["yes", None, "1", ""], dtype="string"),
    ],
    ids=["bool", "object-none", "object-nan", "boolean-na", "float-nan", "object-text", "string"],
)
def test_every_input_class_reads_as_bool_flags(column):
    got = _flag(column)
    assert got.dtype == bool
    assert got.tolist() == BOOL
    assert got.index.equals(column.index)


def test_an_object_column_that_mixes_kinds_reads_each_value_by_its_kind():
    mixed = pd.Series([True, 2, None, 0, " TRUE ", "no", 1.0, np.float64(0.0)], dtype=object)
    assert _flag(mixed).tolist() == [True, True, False, False, True, False, True, False]


def test_numbers_are_true_when_nonzero():
    assert _flag(pd.Series([0, 1, 2, -1], dtype="int64")).tolist() == [False, True, True, True]
    assert _flag(pd.Series(pd.array([1, pd.NA, 0], dtype="Int64"))).tolist() == [True, False, False]


@pytest.mark.parametrize("value", ["Y", "abc", "on", "T", {"a": 1}])
def test_other_text_and_other_values_are_refused_by_name(value):
    """Flag text that is no true word and no false word, and a value that is no number and no text, raise ValueError
    naming the value (owner ruling 2026-12-04): a flag spelled another way is refused, not read as true or false."""
    with pytest.raises(ValueError, match=re.escape(repr(value))):
        _flag(pd.Series([True, value, None], dtype=object))


def test_the_index_is_kept():
    column = pd.Series([True, None], index=[7, 7], dtype=object)
    got = _flag(column)
    assert got.index.tolist() == [7, 7] and got.tolist() == [True, False]


@pytest.mark.parametrize("dtype", ["string[python]", "string[pyarrow]"])
def test_text_dtypes_read_by_their_word(dtype):
    assert _flag(pd.Series(["True", None, "False"], dtype=dtype)).tolist() == [True, False, False]


def test_arrow_and_categorical_flags_read_as_bools():
    assert _flag(pd.Series([True, None, False], dtype="bool[pyarrow]")).tolist() == [True, False, False]
    assert _flag(pd.Series([True, False, True], dtype="category")).tolist() == [True, False, True]
    assert _flag(pd.Series(["True", "False", "True"], dtype="category")).tolist() == [True, False, True]


def test_an_all_missing_column_reads_false():
    assert _flag(pd.Series([None, None], dtype=object)).tolist() == [False, False]


def test_the_default_text_dtype_reads_by_its_word():
    """pandas' own dtype for text with a missing value: ``str`` on pandas 3 (the missing value is NaN), ``object`` on
    pandas 2 (None)."""
    s = pd.Series(["True", None, "False"])
    assert _flag(s).tolist() == [True, False, False]
