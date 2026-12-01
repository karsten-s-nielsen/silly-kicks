"""Version gates for the declared pandas floor (``pandas>=2.1.1``, ``numpy>=1.26.0``; ADR-057).

Two pandas changes after the floor matter to this library:

- pandas 2.2.1 compares a read-only object-dtype array with a scalar. Before it, the compare needs a writeable
  buffer and raises "buffer source array is read-only". :data:`PANDAS_COMPARES_READ_ONLY_OBJECT` is the gate;
  :mod:`silly_kicks.id_compat` copies such an input on the earlier versions only.
- pandas 2.2 gives ``.to_numpy()`` of a nullable numeric column a numpy dtype (float64 with NaN for missing
  integers). Before it, the result is an object array of ``pd.NA``, and a compare on it gives ``pd.NA``, which
  raises inside a ``&`` or a truth test. :func:`masked_to_numpy` gives the pandas 2.2 result on every version.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

__all__ = ["PANDAS_COMPARES_READ_ONLY_OBJECT", "masked_to_numpy"]

_PANDAS = np.lib.NumpyVersion(pd.__version__)

#: pandas compares a read-only object-dtype array with a scalar (pandas >= 2.2.1, measured at the floor job).
PANDAS_COMPARES_READ_ONLY_OBJECT: Final[bool] = _PANDAS >= "2.2.1"

#: pandas gives ``.to_numpy()`` of a nullable numeric column a numpy dtype (pandas >= 2.2).
_PANDAS_MASKED_TO_NUMPY_NATIVE: Final[bool] = _PANDAS >= "2.2.0"


def masked_to_numpy(s: pd.Series) -> np.ndarray:
    """``s.to_numpy()`` as pandas 2.2 and later give it, on every supported pandas.

    A nullable integer column becomes float64 with NaN where it holds ``<NA>`` (int64 where it holds none); a
    nullable float column becomes its numpy float dtype with NaN. Every other dtype is ``s.to_numpy()``.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks._pandas_compat import masked_to_numpy
    >>> masked_to_numpy(pd.Series([1, None, 3], dtype="Int64")).tolist()
    [1.0, nan, 3.0]
    >>> masked_to_numpy(pd.Series([1, 2], dtype="Int64")).dtype
    dtype('int64')
    """
    if _PANDAS_MASKED_TO_NUMPY_NATIVE:
        return s.to_numpy()
    values = s.array
    if isinstance(values, pd.arrays.IntegerArray):
        if values.isna().any():
            return s.to_numpy(dtype=np.float64, na_value=np.nan)
        return s.to_numpy(dtype=np.dtype(values.dtype.type))
    if isinstance(values, pd.arrays.FloatingArray):
        return s.to_numpy(dtype=np.dtype(values.dtype.type), na_value=np.nan)
    return s.to_numpy()
