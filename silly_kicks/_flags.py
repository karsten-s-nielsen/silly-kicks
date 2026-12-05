"""One reading of a flag column (``is_ball``, ``is_goalkeeper``): the library's only cast of a flag to ``bool``.

A flag is true for ``True``, a nonzero number, or the text ``"true"``, ``"1"`` or ``"yes"``; false for ``False``, zero,
the text ``"false"``, ``"0"``, ``"no"`` or ``""``, and a missing value (None, NaN, ``pd.NA``). Text is read in any case,
outer spaces ignored. Any other value (other text, or a value that is no number and no text) raises ``ValueError``
naming it: a flag spelled another way is refused, not read as true or false (owner ruling 2026-12-04). This holds for
``bool``, nullable ``boolean``, numeric, ``object`` and string columns, and for an ``object`` column that mixes them
(each value is read by its own kind). The
casts it replaces disagreed: ``.astype(bool)`` reads NaN and the text ``"False"`` as true and raises on a nullable
``boolean`` with NA, and a bare ``~`` on an ``object`` column of Python bools gives -2 and -1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_TRUE_TEXT = ("true", "1", "yes")
_FALSE_TEXT = ("false", "0", "no", "")


def _true_value(v: object) -> bool:
    """One present value of a flag column: a number by value (nonzero is true), text by its word; else a refusal."""
    if isinstance(v, str):
        word = v.strip().lower()
        if word in _TRUE_TEXT:
            return True
        if word in _FALSE_TEXT:
            return False
        raise ValueError(f"flag text {v!r} is neither a true word {_TRUE_TEXT} nor a false word {_FALSE_TEXT}")
    if isinstance(v, (bool, int, float, np.bool_, np.number)):
        return bool(v != 0)
    raise ValueError(f"flag value {v!r} ({type(v).__name__}) is no number and no text")


def _flag(s: pd.Series) -> pd.Series:
    """The flag column ``s`` as a ``bool`` Series on the same index (the semantics of this module).

    Examples
    --------
    >>> _flag(pd.Series([True, None, "False", "yes", 1.0, float("nan")], dtype=object)).tolist()
    [True, False, False, True, True, False]
    >>> _flag(pd.Series([True, 2, None, 0, " TRUE ", "no"], dtype=object)).tolist()
    [True, True, False, False, True, False]
    >>> _flag(pd.Series(["Y", "N"], dtype=object))
    Traceback (most recent call last):
    ...
    ValueError: flag text 'Y' is neither a true word ('true', '1', 'yes') nor a false word ('false', '0', 'no', '')
    """
    if pd.api.types.is_bool_dtype(s.dtype):
        mask = s.fillna(False).to_numpy(dtype=bool) if s.hasnans else s.to_numpy(dtype=bool)
    elif pd.api.types.is_numeric_dtype(s.dtype):
        mask = s.fillna(0).to_numpy() != 0
    else:
        values = s.to_numpy(dtype=object)
        present = ~pd.isna(values)
        mask = np.zeros(len(values), dtype=bool)
        if pd.api.types.infer_dtype(values, skipna=True) in ("boolean", "integer", "floating", "mixed-integer-float"):
            mask[present] = (values[present] != 0).astype(bool)
        else:  # text, or text mixed with other values: each value by its own kind
            mask[present] = [_true_value(v) for v in values[present]]
    return pd.Series(mask, index=s.index, dtype=bool)
