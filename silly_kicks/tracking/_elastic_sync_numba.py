"""numba kernel for the elastic-sync alignment (refit spec 5.8b): the Needleman-Wunsch DP fill.

Mirrors ``_elastic_sync._nw_fill_numpy`` statement for statement: the same additions in the same order and the same
strict comparisons, so the DP table and the back-pointers are bit-identical (IEEE double additions, no reductions,
no BLAS). ``_elastic_sync._nw_fill`` loads this module through ``silly_kicks._numba_dispatch.import_kernels`` unless
``SILLY_KICKS_ELASTIC_SYNC_FORCE_NUMPY=1`` selects the numpy reference; a missing numba raises
``NumbaUnavailableError``, never a silent fallback.
"""

from __future__ import annotations

import os

import numpy as np

try:
    from numba import njit  # type: ignore[import-not-found]
except ImportError as e:
    raise ImportError(
        "numba is required for _elastic_sync_numba (numba is a core dependency of silly-kicks; "
        "repair the install: pip install --force-reinstall silly-kicks)"
    ) from e

# The on-disk cache is opt-in, as for every kernel module (see `_ball_carrier_numba`: a read-only install has no
# writable cache locator, and numba then raises RuntimeError at import).
_NUMBA_CACHE = os.environ.get("SILLY_KICKS_NUMBA_CACHE", "0") == "1" or bool(os.environ.get("NUMBA_CACHE_DIR"))


@njit(cache=_NUMBA_CACHE)
def _nw_fill_numba(sm: np.ndarray, ge: float, gc: float, r: float) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover
    m, n = sm.shape
    neg = -np.inf
    dp = np.full((m + 1, n + 1), neg)
    bp = np.zeros((m + 1, n + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                continue
            best = neg
            move = 0
            if j > 0:
                v = dp[i, j - 1] + gc
                if v > best:
                    best, move = v, 2
            if i > 0:
                v = dp[i - 1, j] + ge
                if v > best:
                    best, move = v, 3
            if i > 0 and j > 0:
                v = dp[i - 1, j - 1] + sm[i - 1, j - 1]
                if v > best:
                    best, move = v, 1
                v = dp[i - 1, j] + sm[i - 1, j - 1] + r
                if v > best:
                    best, move = v, 4
            dp[i, j] = best
            bp[i, j] = move
    return dp, bp
