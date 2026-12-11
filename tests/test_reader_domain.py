"""ADR-141, the reader's declared domain (the memory incident of 2026-12-08).

`float_values` refuses, by name, a `time_seconds` outside the declared domain, on each dtype path. The other side
of the band: the bounds, a missing value, a period of any value and a column of another name pass.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from silly_kicks._missing import float_values

#: The declared domain, as the reader holds it (``DOMAIN``).
_BOUNDS = {"time_seconds": (-86_400.0, 86_400.0)}

_PATHS = {
    "float64": lambda vals: pd.Series(vals, dtype="float64"),
    "object": lambda vals: pd.Series(vals, dtype=object),
    "Float64": lambda vals: pd.Series(vals, dtype="Float64"),
}


@pytest.mark.parametrize("path", sorted(_PATHS))
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("time_seconds", 16_777_217.0),
        ("time_seconds", -86_401.0),
    ],
)
def test_a_value_outside_the_domain_is_refused_by_name(path, name, value):
    values = _PATHS[path]([1.0, value, None]).rename(name)
    want = rf"^{name} holds {re.escape(repr(value))} at row 1, outside its declared domain"  # the value as a float
    with pytest.raises(ValueError, match=want):
        float_values(values)


def test_a_period_is_not_checked():
    out = float_values(pd.Series([1, 16, 0, 2**53 + 1], dtype="int64", name="period_id"))
    assert out.tolist() == [1.0, 16.0, 0.0, float(2**53 + 1)]


@pytest.mark.parametrize("path", sorted(_PATHS))
@pytest.mark.parametrize("name", sorted(_BOUNDS))
def test_the_bounds_and_a_missing_value_pass(path, name):
    lo, hi = _BOUNDS[name]
    values = _PATHS[path]([lo, hi, None]).rename(name)
    out = float_values(values)
    assert out[:2].tolist() == [lo, hi]
    assert np.isnan(out[2])


def test_a_column_of_another_name_is_not_checked():
    out = float_values(pd.Series([2.0**53 + 2], name="frame_id"))
    assert out.tolist() == [2.0**53 + 2]


def test_the_reader_declares_the_domain():
    from silly_kicks._missing import DOMAIN  # inside the test: a reader with no domain fails here, not at collection

    assert DOMAIN == _BOUNDS
