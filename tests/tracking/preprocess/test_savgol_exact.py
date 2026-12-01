"""The deterministic Savitzky-Golay filter (refit 4.144.0; owner ruling 2026-11-22, the cross-machine finding).

scipy's ``savgol_coeffs`` solves a LAPACK least-squares problem whose bits vary by CPU and by scipy/numpy version
(measured: Windows x86 numpy 2.2.6 / scipy 1.15.3 against Linux aarch64 numpy 2.4.4 / scipy 1.17.1 differ on every
tested window). ``silly_kicks.tracking.preprocess._savgol`` computes the weights EXACTLY in rational arithmetic and
rounds them once to float64, so they carry the same bits on every machine; the application is scipy's own
``convolve1d`` for the interior (bit-identical across those machines, measured) and a fixed-order exact sum for the
``interp`` edges. These tests pin the bits (so CI on x86 and the DGX on aarch64 check the same values) and hold the
filter to scipy's ``savgol_filter`` up to rounding.
"""

from __future__ import annotations

import hashlib
from fractions import Fraction

import numpy as np
import pytest
from scipy.signal import savgol_filter

from silly_kicks.tracking.preprocess._savgol import savgol_coeffs_exact, savgol_filter_exact


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def _signal(n: int = 64) -> np.ndarray:
    """A machine-independent input: basic float operations only (no RNG, no transcendental functions)."""
    k = np.arange(n, dtype=np.float64)
    return k * 0.25 + (k * k) * 0.0125 + (k % 7) * 0.5 - (k % 3) * 0.75


def test_the_classic_five_point_quadratic_weights_are_exact():
    """W=5, p=2 at the centre: (-3, 12, 17, 12, -3) / 35 (Savitzky & Golay 1964), each rounded once."""
    want = tuple(float(Fraction(v, 35)) for v in (-3, 12, 17, 12, -3))
    assert savgol_coeffs_exact(5, 2) == want


def test_the_derivative_weights_carry_the_sample_spacing_exactly():
    """W=5, p=2, first derivative at the centre: (-2, -1, 0, 1, 2) / (10 * delta), delta folded in as an exact
    rational (the float delta's own binary value), so no float division can move a bit."""
    delta = 0.04
    want = tuple(float(Fraction(v, 10) / Fraction(delta)) for v in (-2, -1, 0, 1, 2))
    assert savgol_coeffs_exact(5, 2, deriv=1, delta=delta) == want


def test_an_off_centre_position_is_the_same_fit_evaluated_elsewhere():
    """The `interp` edge weights: the fit to the window evaluated at offset 0 reproduces a polynomial of the fit's
    order exactly (a quadratic is fitted with zero residual)."""
    t = np.arange(7, dtype=np.float64)
    y = 1.5 - 0.25 * t + 0.125 * t * t
    for pos in range(7):
        w = np.asarray(savgol_coeffs_exact(7, 2, pos=pos))
        assert abs(float(w @ y) - y[pos]) < 1e-12


@pytest.mark.parametrize("window,poly", [(5, 2), (7, 2), (9, 3), (11, 2), (13, 3)])
@pytest.mark.parametrize("deriv", [0, 1, 2])
def test_the_filter_equals_scipy_up_to_rounding(window, poly, deriv):
    """Same algorithm as scipy's `savgol_filter(mode="interp")`; only the coefficient solve differs (exact against
    LAPACK), so the outputs agree to rounding error."""
    x = _signal(80)
    ours = savgol_filter_exact(x, window, poly, deriv=deriv, delta=0.04)
    theirs = np.asarray(savgol_filter(x, window, poly, deriv=deriv, delta=0.04), dtype=float)
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9 * max(1.0, float(np.max(np.abs(theirs)))))


#: The pinned bits (sha256 of the float64 bytes), identical on every machine BY CONSTRUCTION of the weights and by
#: the measured determinism of the application. CI (x86) and the DGX (aarch64) both run this test.
_PINNED = {
    "coeffs_w11_p2_d0": "8a394e4d6ab7cb2986b28e22f93c33d3d8a98fa4c72a9d5479c81f304f6cba4b",
    "coeffs_w11_p2_d1": "f5a909c2fbf5e1746c9741cc6e01bfd4dcdbadc414fac08c1298a1accb476b34",
    "filter_w11_p2_d0": "1eaa94bca69d1ad3226539f85e64a29bc42508ee3049e4f4a1e1581e38853552",
    "filter_w11_p2_d1": "4a19237ecdb8543fde97cec6120350f21e95e6dbceba9c01c8332da54983ea09",
    "filter_w11_p2_d2": "1dffdcd5ca7780c6d5b8bb86c9125b3f21019070d8d5c21f54410b12a734680d",
}


def _values() -> dict[str, str]:
    x = _signal(64)
    return {
        "coeffs_w11_p2_d0": _sha(savgol_coeffs_exact(11, 2)),
        "coeffs_w11_p2_d1": _sha(savgol_coeffs_exact(11, 2, deriv=1, delta=0.04)),
        "filter_w11_p2_d0": _sha(savgol_filter_exact(x, 11, 2)),
        "filter_w11_p2_d1": _sha(savgol_filter_exact(x, 11, 2, deriv=1, delta=0.04)),
        "filter_w11_p2_d2": _sha(savgol_filter_exact(x, 11, 2, deriv=2, delta=0.04)),
    }


def test_the_bits_are_pinned_on_every_machine():
    got = _values()
    assert all(v is not None for v in _PINNED.values()), f"pin these values: {got}"
    assert got == _PINNED


def test_a_series_shorter_than_the_window_is_refused_like_scipy():
    with pytest.raises(ValueError, match="window_length"):
        savgol_filter_exact(np.arange(4, dtype=np.float64), 5, 2)
