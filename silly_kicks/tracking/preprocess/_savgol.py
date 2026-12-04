"""Deterministic Savitzky-Golay filtering: the same bits on every machine (refit 4.144.0; owner ruling 2026-11-22).

``scipy.signal.savgol_coeffs`` solves a LAPACK least-squares problem for the filter weights, and the bits of that
solve vary by CPU and by scipy/numpy version: measured on Windows x86 (numpy 2.2.6, scipy 1.15.3) against Linux
aarch64 (numpy 2.4.4, scipy 1.17.1), every tested window differed. Velocities then differ by about 1e-13, and a
tree model fed those velocities (the ghost goalkeeper) can take the other branch of a split -- an output that moves
by metres between machines from a last-bit input difference.

Here the weights are computed EXACTLY. The least-squares fit of a polynomial of order ``polyorder`` to
``window_length`` points ``t_i = i - pos`` has the integer design matrix ``A[i, j] = t_i ** j``; the weights of its
``deriv``-th derivative at ``t = 0`` are row ``deriv`` of ``(A^T A)^-1 A^T`` times ``deriv!``, divided by
``delta ** deriv``. All of it is rational arithmetic (``fractions.Fraction``, the float ``delta`` taken as its exact
binary value) and each weight is rounded ONCE to float64 -- so the weights are a function of the arguments alone.

The application keeps scipy's own steps for ``mode="interp"``: ``scipy.ndimage.convolve1d`` for the interior
(bit-identical across those machines given identical weights, measured), and for the ``window_length // 2`` points
at each end, the fit to the first or last ``window_length`` samples evaluated there -- scipy fits a polynomial with
``numpy.polyfit`` (another LAPACK solve); here it is the exact off-centre weight vector of the same fit, summed in a
fixed order (``math.fsum``). The output equals scipy's ``savgol_filter`` up to rounding.
"""

from __future__ import annotations

import functools
import math
from fractions import Fraction

import numpy as np
from scipy.ndimage import convolve1d


def _solve_exact(matrix: list[list[Fraction]], rhs: list[list[Fraction]]) -> list[list[Fraction]]:
    """``matrix^-1 @ rhs`` by Gauss-Jordan elimination over the rationals (``matrix`` is the small, symmetric,
    positive-definite normal matrix ``A^T A``)."""
    n = len(matrix)
    aug = [row[:] + rrow[:] for row, rrow in zip(matrix, rhs, strict=True)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        p = aug[col][col]
        aug[col] = [v / p for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col], strict=True)]
    return [row[n:] for row in aug]


@functools.lru_cache(maxsize=512)
def savgol_coeffs_exact(
    window_length: int, polyorder: int, deriv: int = 0, delta: float = 1.0, pos: int | None = None
) -> tuple[float, ...]:
    """The Savitzky-Golay weights, in SAMPLE order (weight ``i`` multiplies sample ``i`` of the window), of the
    ``deriv``-th derivative of the order-``polyorder`` least-squares fit evaluated at sample ``pos`` (default the
    centre). Exact rational arithmetic, each weight rounded once to float64: the same bits on every machine.

    Examples
    --------
    >>> w = savgol_coeffs_exact(5, 2)  # the classic five-point quadratic smoother
    >>> [round(v * 35) for v in w]
    [-3, 12, 17, 12, -3]
    """
    if window_length % 2 != 1:
        raise ValueError(f"window_length must be odd, got {window_length}")
    if not 0 <= polyorder < window_length:
        raise ValueError(f"polyorder must be in [0, window_length), got {polyorder}")
    if deriv > polyorder:
        return (0.0,) * window_length
    pos = window_length // 2 if pos is None else pos
    if not 0 <= pos < window_length:
        raise ValueError(f"pos must be in [0, window_length), got {pos}")
    t = [Fraction(i - pos) for i in range(window_length)]
    powers = [[ti**j for ti in t] for j in range(polyorder + 1)]  # A^T, (p+1) x W
    normal = [[sum((a * b for a, b in zip(powers[r], powers[c], strict=True)), Fraction(0))
               for c in range(polyorder + 1)]
              for r in range(polyorder + 1)]  # fmt: skip
    rows = _solve_exact(normal, powers)  # (A^T A)^-1 A^T
    scale = Fraction(math.factorial(deriv)) / Fraction(delta) ** deriv
    return tuple(float(v * scale) for v in rows[deriv])


def savgol_filter_exact(
    x: np.ndarray, window_length: int, polyorder: int, *, deriv: int = 0, delta: float = 1.0
) -> np.ndarray:
    """``scipy.signal.savgol_filter(x, window_length, polyorder, deriv=deriv, delta=delta)`` (``mode="interp"``,
    1-D) with exact weights: the same bits on every machine, equal to scipy's output up to rounding.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.arange(8, dtype=np.float64) * 0.5  # a straight line is its own quadratic fit
    >>> np.allclose(savgol_filter_exact(x, 5, 2), x)
    True
    >>> np.allclose(savgol_filter_exact(x, 5, 2, deriv=1, delta=0.5), 1.0)  # slope 0.5 per 0.5 s
    True
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if window_length > n:
        raise ValueError("If mode is 'interp', window_length must be less than or equal to the size of x.")
    centre = np.asarray(savgol_coeffs_exact(window_length, polyorder, deriv, delta), dtype=np.float64)
    y = convolve1d(x, centre[::-1], mode="constant")  # convolve1d correlates with the reversed kernel
    half = window_length // 2
    head, tail = x[:window_length], x[n - window_length :]
    for k in range(half):
        w = savgol_coeffs_exact(window_length, polyorder, deriv, delta, pos=k)
        y[k] = math.fsum(wi * xi for wi, xi in zip(w, head.tolist(), strict=True))
        w = savgol_coeffs_exact(window_length, polyorder, deriv, delta, pos=window_length - half + k)
        y[n - half + k] = math.fsum(wi * xi for wi, xi in zip(w, tail.tolist(), strict=True))
    return y
