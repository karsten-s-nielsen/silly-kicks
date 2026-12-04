"""Oracle reference (refit spec 5.8b, the cover-shadow family's per-point xT lookup): ``values_at_points`` as it stood
before that change (two pandas Series per call through ``_get_cell_indexes``). Source: silly_kicks/xthreat/_physical.py
at main 6eee84ce, copied verbatim; only the name differs. Test-only: tests/oracles/test_xt_values_at_points_oracle.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.xthreat._grid import _get_cell_indexes
from silly_kicks.xthreat._model import ExpectedThreat
from silly_kicks.xthreat._physical import require_fitted_xt


def values_at_points_reference(
    model: ExpectedThreat | str | None,
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    *,
    require_fitted: bool = True,
) -> np.ndarray:
    """Per-point xT at action-LTR coords -- exact ``rate(use_interpolation=False)`` semantics.

    Nearest-cell lookup through the frozen cell indexer with the ``(n_rows-1)-yj`` row
    inversion. NaN coordinates map to NaN rather than raising (real provider data carries
    NaN coords; ``_get_cell_indexes`` casts to int64 and would raise).

    Parameters
    ----------
    model : ExpectedThreat
        A fitted xT model.
    x : np.ndarray or pd.Series
        Action-LTR x coordinates in metres.
    y : np.ndarray or pd.Series
        Action-LTR y coordinates in metres.
    require_fitted : bool, default True
        When ``False``, relax ONLY the all-zero-grid check — see :func:`physical_grid` for
        the full rationale. ``None`` and a variant-name ``str`` still fail closed.

    Returns
    -------
    np.ndarray
        xT value per point; NaN where either coordinate is NaN.

    Examples
    --------
    Value a completed pass::

        from silly_kicks.xthreat import values_at_points

        gain = values_at_points(xt, a["end_x"], a["end_y"]) - values_at_points(
            xt, a["start_x"], a["start_y"]
        )
    """
    # Same opt-out contract as physical_grid: relax ONLY the all-zero-grid check, for callers
    # whose own contract is to degrade rather than raise (compute_blocking_score; the
    # calibration harness legitimately fits an all-zero grid from a slim corpus). None and a
    # variant-name str still fail closed.
    if require_fitted or model is None or isinstance(model, str):
        require_fitted_xt(model, caller="values_at_points")

    grid = np.asarray(model.xT, dtype=float)  # type: ignore[union-attr]
    n_rows, n_cols = grid.shape
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    result = np.full(xa.shape, np.nan, dtype=float)
    valid = np.isfinite(xa) & np.isfinite(ya)
    if valid.any():
        xi, yj = _get_cell_indexes(pd.Series(xa[valid]), pd.Series(ya[valid]), n_cols, n_rows)
        result[valid] = grid[(n_rows - 1) - yj.to_numpy(), xi.to_numpy()]
    return result
