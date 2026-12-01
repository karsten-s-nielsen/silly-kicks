"""The bitwise comparison of an oracle's two outputs: ``None`` when equal, else the first difference in words.

Equal means the same type and shape, the same columns in the same order with the same dtypes, the same index, and
the same values bit for bit (a float compares by its exact value, NaN equals NaN in the same place, ``<NA>`` equals
``<NA>``). The first difference names its column and row, so a production run reports where it diverged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


def _same(a: Any, b: Any) -> bool:
    a_na, b_na = a is pd.NA or a is None, b is pd.NA or b is None
    if a_na or b_na:
        return a_na and b_na and type(a) is type(b)
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return (np.isnan(a) and np.isnan(b)) or (a == b and np.signbit(a) == np.signbit(b))
    return bool(a == b) and type(a) is type(b)


def _value(x: Any) -> str:
    return "<NA>" if x is pd.NA else repr(x.item() if isinstance(x, np.generic) else x)


def _series(a: pd.Series, b: pd.Series, where: str) -> str | None:
    if a.dtype != b.dtype:
        return f"{where} dtype {a.dtype} != {b.dtype}"
    va, vb = a.to_numpy(dtype=object), b.to_numpy(dtype=object)
    for i, (x, y) in enumerate(zip(va, vb, strict=True)):
        if not _same(x, y):
            return f"{where} row {i}: {_value(x)} != {_value(y)}"
    return None


def first_difference(a: Any, b: Any) -> str | None:
    """The first difference between ``a`` (the old output) and ``b`` (the new one), or ``None`` when bit-equal."""
    if type(a) is not type(b):
        return f"type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, pd.DataFrame):
        if list(a.columns) != list(b.columns):
            return f"columns {list(a.columns)} != {list(b.columns)}"
        if len(a) != len(b):
            return f"length {len(a)} != {len(b)}"
        idx = _series(pd.Series(a.index), pd.Series(b.index), "index")
        if idx is not None:
            return idx
        for col in a.columns:
            diff = _series(a[col], b[col], f"column {col!r}")
            if diff is not None:
                return diff
        return None
    if isinstance(a, pd.Series):
        if len(a) != len(b):
            return f"length {len(a)} != {len(b)}"
        return _series(pd.Series(a.index), pd.Series(b.index), "index") or _series(a, b, f"series {a.name!r}")
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return f"array {a.dtype}{a.shape} != {b.dtype}{b.shape}"
        for i, (x, y) in enumerate(zip(a.reshape(-1).tolist(), b.reshape(-1).tolist(), strict=True)):
            if not _same(x, y):
                return f"row {i}: {_value(x)} != {_value(y)}"
        return None
    if isinstance(a, Mapping):
        if list(a) != list(b):
            return f"keys {list(a)} != {list(b)}"
        for k in a:
            diff = first_difference(a[k], b[k])
            if diff is not None:
                return f"key {k!r}: {diff}" if not diff.startswith("key ") else f"key {k!r}/{diff}"
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            diff = first_difference(x, y)
            if diff is not None:
                return f"item {i}: {diff}"
        return None
    return None if _same(a, b) else f"{_value(a)} != {_value(b)}"
