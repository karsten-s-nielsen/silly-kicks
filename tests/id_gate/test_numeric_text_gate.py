"""The numeric-text gate (ADR-141): numeric text in ``period_id`` or ``time_seconds`` has the meaning of its number.

Numeric text (``"1"``, ``"98.0"``) is a supported spelling of a complete column. The gate takes every case of the
missing-value gate (an entry, a table argument and a column) but the converters' cases, which vary a provider's native
columns. It spells the column as the text of each value (``str`` of each number: the same numbers) and compares the
call with the float64 spelling, the missing-value gate's reference. The text equals the reference when both raise the
same exception class, or both return results that are equal by that gate's value form once the varied column is read
as its numbers wherever the result holds it (a frame's column, a series, a field of a one-row series, a field or a key
of that name, and its copy in a game state), by index, by the dtype of every column but the varied one, and by
warning classes. A schema validator warns on a dtype that is not the schema's, by its contract: its warning is
declared (``DTYPE_REPORTERS``), and a test holds that it still warns. The missing-value gate pins the cases.
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import tests.id_gate.test_id_gate as G
import tests.id_gate.test_missing_value_gate as M

KEYS = [k for k in M.KEYS if k not in M.CONVERTERS]
#: Entries whose warning follows the dtype by their contract: a schema validator warns on each column whose dtype is
#: not the schema's, and numeric text is not the schema's dtype. Their values are compared; their warnings are not.
DTYPE_REPORTERS = {
    "silly_kicks.spadl.utils.validate_spadl": ("df", "time_seconds"),
    "silly_kicks.atomic.spadl.utils.validate_atomic_spadl": ("df", "time_seconds"),
}


def _carried(name: Any, col: str) -> bool:
    """The varied column, or its copy in a game state (``time_seconds_a0``)."""
    return isinstance(name, str) and re.fullmatch(rf"{col}(_a\d+)?", name) is not None


def _as_text(table: pd.DataFrame, col: str) -> pd.DataFrame:
    """The column as the text of each value; a missing value stays missing."""
    return table.assign(**{col: table[col].astype(object).map(lambda v: v if M._is_missing(v) else str(v))})


def _number(v: Any) -> float:
    return np.nan if M._is_missing(v) else float(v)


def _column(s: pd.Series) -> pd.Series:
    return pd.Series([_number(v) for v in s], index=s.index, name=s.name, dtype="float64")


def _numbers(x: Any, col: str, name: Any = None, depth: int = 0) -> Any:
    """Wherever the result holds the varied column, its values as float64 numbers. A one-row result as a series (its
    index holds the column) is read as an object series, so that both spellings take the gate's one-row form."""
    if isinstance(x, pd.DataFrame):
        carried = [c for c in x.columns if _carried(c, col)]
        return x.assign(**{c: _column(x[c]) for c in carried}) if carried else x
    if isinstance(x, pd.Series):
        if _carried(x.name, col):
            return _column(x)
        if col in x.index and x.index.is_unique:
            row = x.astype(object)
            row[col] = _number(x[col])
            return row
        return x
    if depth > 6:
        return x
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        fields = getattr(x, "_fields")  # noqa: B009 - a NamedTuple, which the type checker sees as a tuple
        return type(x)(*(_numbers(v, col, f, depth + 1) for f, v in zip(fields, x, strict=True)))
    if isinstance(x, (tuple, list)):
        return type(x)(_numbers(v, col, None, depth + 1) for v in x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {k: _numbers(v, col, k, depth + 1) for k, v in x.items()}
    return _number(x) if _carried(name, col) and isinstance(x, (str, int, float, np.number)) else x


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.slow) if k in G.SLOW else k for k in KEYS])
def test_numeric_text_has_the_meaning_of_its_number(key: str) -> None:
    fn, complete = M._call_of(key)
    red = []
    for name, col in M._cases(key):
        kw = complete | M._optional(key).get(name, {})
        call, table = (
            (fn, kw[name]) if isinstance(kw[name], pd.DataFrame) else M._through_builder(key, fn, name, kw[name])
        )
        ref, got = (
            _read(M._outcome(call, kw | {name: M._spelled(table, col, M.REFERENCE, every=False, missing=False)}), col),
            _read(M._outcome(call, kw | {name: _as_text(table, col)}), col),
        )
        same = bool(ref.raised or got.raised) or M._norm(ref.value) == M._norm(got.value)
        if why := M._difference(ref, got, same, col, DTYPE_REPORTERS.get(key) != (name, col)):
            red.append(f"{name}.{col}: {why}")
    assert not red, f"{key}: numeric text differs from its number: " + "; ".join(red)


def _read(run: Any, col: str) -> Any:
    """The outcome with the varied column read as its numbers in the result."""
    return run if run.raised else dataclasses.replace(run, value=_numbers(run.value, col))


@pytest.mark.parametrize("key", sorted(DTYPE_REPORTERS))
def test_a_dtype_reporter_warns_on_numeric_text(key: str) -> None:
    """The declared warning exists: numeric text warns about its column, its number does not (ADR-056: the list only
    shrinks). Under pandas 3 the as-built table warns about another column (``str`` text), so the test reads the
    warnings that name the column."""
    fn, complete = M._call_of(key)
    name, col = DTYPE_REPORTERS[key]

    def naming(table: pd.DataFrame) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn(**complete | {name: table})
        return [str(w.message) for w in caught if f"'{col}'" in str(w.message)]

    assert not naming(M._spelled(complete[name], col, M.REFERENCE, every=False, missing=False))
    assert naming(_as_text(complete[name], col))
