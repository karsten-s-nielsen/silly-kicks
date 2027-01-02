"""Circular statistics for coordination phase analysis (Bourbousson 2010 relative-phase bins).

Pure numpy. All angles are degrees at the surface; the phasor ``z`` is a unit complex number carrying the
relative phase, so summaries reduce a vector sum ``z_sum`` and a count ``n`` rather than raw angle lists.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

#: Bourbousson relative-phase histogram: twelve 30-deg bins, centred on these degrees (the -180 bin wraps).
HIST_BIN_CENTRES_DEG: tuple[int, ...] = (-180, -150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150)
HIST_BIN_LABELS: tuple[str, ...] = (
    "m180",
    "m150",
    "m120",
    "m090",
    "m060",
    "m030",
    "p000",
    "p030",
    "p060",
    "p090",
    "p120",
    "p150",
)


def wrap_deg(a: npt.ArrayLike) -> np.ndarray:
    """Wrap degrees into ``(-180, 180]`` (180 kept, -180 folded up to +180).

    Examples
    --------
    >>> from silly_kicks.coordination._kernels._circular import wrap_deg
    >>> wrap_deg([190.0, -180.0, 45.0]).tolist()
    [-170.0, 180.0, 45.0]
    """
    a = np.asarray(a, dtype=np.float64)
    w = (a + 180.0) % 360.0 - 180.0
    return np.where(w == -180.0, 180.0, w)


def circular_summary(z_sum: npt.ArrayLike, n: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce a phasor vector sum to ``(mean_deg, R, circ_sd_deg)``.

    ``mean_deg = deg(arg(z_sum))``; ``R = |z_sum| / n`` (mean resultant length); the circular SD is
    ``deg(sqrt(-2 ln R))``. ``n == 0`` yields NaN for all three; ``R == 0`` yields ``+inf`` for the SD.

    Examples
    --------
    Two phasors at +10 and -10 degrees: mean 0, concentration cos(10 degrees):

    >>> import numpy as np
    >>> from silly_kicks.coordination._kernels._circular import circular_summary
    >>> z_sum = np.exp(1j * np.radians([10.0, -10.0])).sum()
    >>> mean_deg, r, circ_sd_deg = circular_summary(z_sum, 2)
    >>> round(float(mean_deg), 6), round(float(r), 4)
    (0.0, 0.9848)
    """
    z_sum = np.asarray(z_sum, dtype=np.complex128)
    n = np.asarray(n, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.abs(z_sum) / n
        mean_deg = np.degrees(np.angle(z_sum))
        circ_sd_deg = np.degrees(np.sqrt(-2.0 * np.log(r)))
    bad = n == 0
    mean_deg = np.where(bad, np.nan, mean_deg)
    r = np.where(bad, np.nan, r)
    circ_sd_deg = np.where(bad, np.nan, circ_sd_deg)
    return mean_deg, r, circ_sd_deg


def hist_bin_index(z: npt.ArrayLike) -> np.ndarray:
    """Index (int8, 0..11) into :data:`HIST_BIN_CENTRES_DEG` for each unit phasor ``z``.

    Each bin spans ``[centre - 15, centre + 15)``; the +/-180 bin wraps (an angle in ``[165, 180]`` and one
    in ``(-180, -165)`` both fall in bin 0).

    Examples
    --------
    >>> import numpy as np
    >>> from silly_kicks.coordination._kernels._circular import hist_bin_index
    >>> hist_bin_index(np.exp(1j * np.radians([0.0, 170.0, -170.0]))).tolist()  # the +/-180 bin wraps
    [6, 0, 0]
    """
    a = np.degrees(np.angle(np.asarray(z)))  # (-180, 180]
    return np.asarray((np.floor((a + 195.0) / 30.0).astype(np.int64) % 12).astype(np.int8))


def near_in_phase(z: npt.ArrayLike, near_deg: float) -> np.ndarray:
    """True where the unit phasor ``z`` is within ``near_deg`` of 0 phase: ``Re(z) >= cos(near_deg)``.

    Examples
    --------
    >>> import numpy as np
    >>> from silly_kicks.coordination._kernels._circular import near_in_phase
    >>> near_in_phase(np.exp(1j * np.radians([5.0, 60.0])), 30.0).tolist()
    [True, False]
    """
    return np.asarray(np.real(z) >= np.cos(np.radians(near_deg)))


def circular_reliability(values_deg: npt.ArrayLike, groups: npt.ArrayLike) -> tuple[float, float]:
    """Rotation-invariant circular reliability (TF-58 §8.5) and the overall mean resultant length.

    The circular analogue of one-way ICC(1) (``scripts/_reliability.icc1``) for circular-mean
    constructs: the same analysis of variance, on the unit vectors of the angles, with the squares of the
    two components in one sum. 1 means that each group has one direction, and 0 that a group says nothing
    about its members (a sample can fall below 0). That sum depends on resultant lengths alone, so the
    statistic is unchanged when a constant is added to every angle -- the ICC of one component is NOT (it is
    origin-dependent), which is why the plain ICC is wrong for a circular mean.

    Angles wrap, so a share between 0 and 1 reads lower at a wide spread: a true share of 0.5 reads 0.46 at
    a spread of 30 degrees, 0.36 at 60 and 0.22 at 90 (made-up normal angles).

    Returns ``(reliability, rbar_total)``. ``rbar_total`` is the overall concentration ``R`` so the
    caller can apply the ``CIRCULAR_RELIABILITY_MIN_RBAR`` floor (circular reliability is undefined as
    concentration -> 0). ``reliability`` is NaN when there are fewer than two groups, no more
    observations than groups, or no total variance (every observation in one direction).

    Examples
    --------
    Two groups, each tight around its own direction: near-perfect reliability:

    >>> from silly_kicks.coordination import circular_reliability
    >>> reliability, rbar_total = circular_reliability([10.0, 12.0, 100.0, 102.0], ["a", "a", "b", "b"])
    >>> round(reliability, 3), round(rbar_total, 2)
    (0.999, 0.71)
    """
    v = np.asarray(values_deg, dtype=np.float64)
    g = np.asarray(groups, dtype=object)
    mask = np.isfinite(v)
    v, g = v[mask], g[mask]
    n = int(v.size)
    if n == 0:
        return float("nan"), float("nan")
    c = np.cos(np.radians(v))
    s = np.sin(np.radians(v))
    rbar_total = float(np.hypot(c.sum(), s.sum()) / n)
    # group the phasor sums by unique group label (numpy only -- kernels forbid pandas)
    _uniq, inverse, n_g = np.unique(g, return_inverse=True, return_counts=True)
    k = int(_uniq.size)
    if k < 2 or n <= k or 1.0 - rbar_total < 1e-12:  # equal angles can end a rounding step below 1
        return float("nan"), rbar_total
    sc = np.zeros(k, dtype=np.float64)
    ss = np.zeros(k, dtype=np.float64)
    np.add.at(sc, inverse, c)
    np.add.at(ss, inverse, s)
    explained = float(((sc**2 + ss**2) / n_g).sum())
    ms_between = (explained - n * rbar_total**2) / (k - 1)
    ms_within = (n - explained) / (n - k)
    n0 = (n - float((n_g**2).sum()) / n) / (k - 1)
    return (ms_between - ms_within) / (ms_between + (n0 - 1.0) * ms_within), rbar_total
