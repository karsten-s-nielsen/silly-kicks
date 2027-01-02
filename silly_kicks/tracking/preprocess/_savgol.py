"""Savitzky-Golay filtering with exact weights: the same bits on every machine (ADR-153).

``scipy.signal.savgol_filter`` solves for its weights with LAPACK, so their last bits hang on the processor. Here a
weight is a rational number that is rounded once to float64. The output equals scipy's (``mode="interp"``) up to
rounding.

References
----------
Savitzky, A., & Golay, M. J. E. (1964). "Smoothing and Differentiation of Data by Simplified Least Squares
Procedures." Analytical Chemistry, 36(8), 1627-1639.

See NOTICE for full bibliographic citation.
"""

from __future__ import annotations

import functools
import math
from fractions import Fraction

import numpy as np
from scipy.ndimage import convolve1d


@functools.cache
def savgol_weights(window: int, poly: int, *, deriv: int, delta: float, pos: int) -> np.ndarray:
    """The weight of each sample of a window for the ``deriv``-th derivative, at sample ``pos``, of the polynomial of
    order ``poly`` that fits the window best (least squares). Read-only.

    Examples
    --------
    >>> [round(35 * w) for w in savgol_weights(5, 2, deriv=0, delta=1.0, pos=2)]
    [-3, 12, 17, 12, -3]
    """
    weights = [Fraction(0)] * window
    basis: list[tuple[list[Fraction], Fraction, Fraction]] = []  # orthogonal polynomials: samples, derivative, norm
    for power in range(poly + 1):
        samples = [Fraction(i - pos) ** power for i in range(window)]
        derivative = Fraction(math.factorial(deriv) if power == deriv else 0)
        for other, other_derivative, norm in basis:
            share = sum((a * b for a, b in zip(samples, other, strict=True)), Fraction(0)) / norm
            samples = [a - share * b for a, b in zip(samples, other, strict=True)]
            derivative -= share * other_derivative
        norm = sum((a * a for a in samples), Fraction(0))
        basis.append((samples, derivative, norm))
        weights = [w + derivative / norm * a for w, a in zip(weights, samples, strict=True)]
    out = np.array([float(w / Fraction(delta) ** deriv) for w in weights])
    out.setflags(write=False)
    return out


def window_length(seconds: float, hz: float, poly_order: int) -> int:
    """The window of ``seconds`` in samples: odd, and at least ``poly_order + 2``, as Savitzky-Golay asks."""
    return max(round(seconds * hz), poly_order + 2) | 1


def savgol_filter(values: np.ndarray, window: int, poly: int, *, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """Filter a series with no missing value that is at least ``window`` (odd) long. The first and the last half window
    read the one-sided weights of the first and the last window, as scipy's ``mode="interp"`` does.

    Examples
    --------
    >>> savgol_filter(np.arange(6.0), 5, 2, deriv=1, delta=0.5).round(9).tolist()
    [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    """
    weights = functools.partial(savgol_weights, window, poly, deriv=deriv, delta=delta)
    half = window // 2
    out = convolve1d(values, weights(pos=half)[::-1], mode="constant")
    for row in range(half):
        out[row] = math.fsum(weights(pos=row) * values[:window])
        out[-1 - row] = math.fsum(weights(pos=window - 1 - row) * values[-window:])
    return out
