"""One reading of a missing value (ADR-141): the library's reader of a numeric column as float64 (a ``period_id`` or
``time_seconds`` column, or a ghost-GK coordinate or velocity).

A missing value has one meaning in every spelling: NaN in a float64 column; None, NaN or ``pd.NA`` in an ``object``
column; ``pd.NA`` in a nullable extension column (``Int64``, ``Float64``). Each reads as NaN. A present numeric value
reads as its float, and so does numeric text (``"1"``, ``"98.0"``), as ``pd.to_numeric`` reads it. A present value
that is not numeric raises ``ValueError``, as pandas' own numeric read does.

Three paths keep the clean path cheap: a float64 column returns its values; another numpy numeric or bool column, or
a nullable numeric extension column, converts in one numpy step; only ``object``, text and other columns take the
object conversion.

The rule holds, from this module's first release, at the corner lookup's places (``FrameSnapshots``,
``compute_corner_run_encoding`` and ``identify_corners``) and at the ghost-GK build's reads of ``x``, ``y``, ``vx``
and ``vy`` (``extract_ghost_gk_features`` and its batch build). It holds across the library from the next landing on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def float_values(values: pd.Series) -> np.ndarray:
    """A numeric column (period, time, coordinate) as float64, each missing spelling (NaN, None, ``pd.NA``) as NaN.

    Parameters
    ----------
    values : pd.Series
        The column, in any dtype.

    Returns
    -------
    np.ndarray
        The values as float64, in the column's order.

    Raises
    ------
    ValueError
        When a present value is not numeric.
    """
    dtype = values.dtype
    if dtype == np.float64:
        return values.to_numpy()
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        return values.to_numpy(dtype=np.float64)
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_numeric_dtype(dtype):
        return values.to_numpy(dtype=np.float64, na_value=np.nan)
    present = values.astype(object)
    return pd.to_numeric(present.where(present.notna(), np.nan), errors="raise").to_numpy(dtype=np.float64)
