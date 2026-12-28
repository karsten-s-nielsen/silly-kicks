"""The Savitzky-Golay weights are exact, so a stored velocity has the same bits on every machine."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.preprocess import PreprocessConfig, derive_velocities, smooth_frames

#: The window of the default config for each frame rate of the providers.
_WINDOWS = {10.0: 5, 25.0: 11, 29.97: 13}


def _track(x, y, hz: float, *, frame_id=None, player_id: str = "p1", is_ball: bool = False) -> pd.DataFrame:
    x = np.asarray(x, dtype=np.float32)
    fid = np.arange(len(x)) if frame_id is None else np.asarray(frame_id)
    return pd.DataFrame(
        {
            "game_id": "g",
            "period_id": 1,
            "frame_id": fid,
            "time_seconds": fid / hz,
            "frame_rate": hz,
            "player_id": player_id,
            "is_ball": is_ball,
            "x": x,
            "y": np.broadcast_to(np.asarray(y, dtype=np.float32), x.shape),
        }
    )


def _derived(frames: pd.DataFrame) -> pd.DataFrame:
    config = PreprocessConfig.default()
    return derive_velocities(smooth_frames(frames, config=config), config=config)


def _solved(window: int, poly: int, deriv: int, delta: float, pos: int) -> list[float]:
    """The weights by Gauss-Jordan elimination of the normal equations over the rationals, each rounded once."""
    t = [Fraction(i - pos) for i in range(window)]
    powers = [[ti**j for ti in t] for j in range(poly + 1)]
    rows = [[sum((a * b for a, b in zip(p, q, strict=True)), Fraction(0)) for q in powers] + p for p in powers]
    for c in range(poly + 1):
        rows[c] = [v / rows[c][c] for v in rows[c]]
        for r in range(poly + 1):
            if r != c:
                rows[r] = [a - rows[r][c] * b for a, b in zip(rows[r], rows[c], strict=True)]
    scale = math.factorial(deriv) / Fraction(delta) ** deriv
    return [float(v * scale) for v in rows[deriv][poly + 1 :]]


@pytest.mark.parametrize("hz", _WINDOWS)
def test_a_player_at_rest_has_the_speed_0(hz):
    half = _WINDOWS[hz] // 2
    places = {"p1": (33.3, 21.7), "p2": (71.9, 5.3), "p3": (88.1, 60.6)}  # no float32 holds one of these numbers
    out = _derived(pd.concat([_track(np.full(100, x), y, hz, player_id=p) for p, (x, y) in places.items()]))
    centre = out[out["frame_id"].between(half, 99 - half)]
    assert len(centre) == 3 * (100 - 2 * half)
    assert (centre["velocity_source"] == "savgol_centred").all()
    assert (centre["speed"] == 0.0).all()


@pytest.mark.parametrize("hz", _WINDOWS)
@pytest.mark.parametrize("deriv", [0, 1, 2])
def test_the_weights_are_the_rounded_rationals(hz, deriv):
    from silly_kicks.tracking.preprocess._savgol import savgol_weights

    window, delta = _WINDOWS[hz], 1.0 / hz
    for pos in range(window):
        got = savgol_weights(window, 3, deriv=deriv, delta=delta, pos=pos)
        assert got.dtype == np.float64
        assert got.tolist() == _solved(window, 3, deriv, delta, pos)
    centred = savgol_weights(window, 3, deriv=deriv, delta=delta, pos=window // 2)
    assert centred.tolist() == ((-1) ** deriv * centred[::-1]).tolist()


def test_the_weights_of_the_five_point_smoother():
    """The known weights of the five-point cubic smoother: (-3, 12, 17, 12, -3) / 35."""
    from silly_kicks.tracking.preprocess._savgol import savgol_weights

    assert savgol_weights(5, 3, deriv=0, delta=1.0, pos=2).tolist() == [v / 35 for v in (-3, 12, 17, 12, -3)]


@pytest.mark.parametrize("hz", _WINDOWS)
def test_a_cubic_is_its_own_fit(hz):
    from silly_kicks.tracking.preprocess._savgol import savgol_filter

    t = np.arange(40) / hz
    cubic = np.polynomial.Polynomial([3.0, -2.0, 0.5, 0.25])
    for deriv in (0, 1, 2):
        got = savgol_filter(cubic(t), _WINDOWS[hz], 3, deriv=deriv, delta=1.0 / hz)
        want = (cubic.deriv(deriv) if deriv else cubic)(t)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


def test_a_segment_of_one_window():
    """A track as long as the window has the exact one-sided weights on both sides; one row less has no fit."""
    from silly_kicks.tracking.preprocess._savgol import savgol_filter

    x = np.array([0, 1, 3, 4, 6, 9, 11, 14, 16, 19, 23]) / 8
    out = _derived(_track(x, 34.0, 25.0))
    smoothed = out["x_smoothed"].to_numpy(dtype=np.float64)
    expected = np.array(
        [
            math.fsum(w * v for w, v in zip(_solved(11, 3, 1, 1.0 / 25.0, pos), smoothed, strict=True))
            for pos in range(11)
        ]
    )
    edges = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    assert savgol_filter(smoothed, 11, 3, deriv=1, delta=1.0 / 25.0)[edges].tolist() == expected[edges].tolist()
    assert out["vx"].to_numpy()[edges].tolist() == expected.astype(np.float32)[edges].tolist()
    assert float(out["vx"].iloc[5]) == pytest.approx(expected[5], rel=1e-6)
    assert out["velocity_source"].tolist() == ["one_sided_fit"] * 5 + ["savgol_centred"] + ["one_sided_fit"] * 5

    shorter = _derived(_track(x[:-1], 34.0, 25.0))
    assert set(shorter["velocity_source"]) == {"finite_difference"}
    np.testing.assert_array_equal(shorter["vx"], np.gradient(x[:-1], 1.0 / 25.0).astype(np.float32))


#: sha256 of the bytes of the stored columns. One value for every machine: Windows x86, Linux x86, Linux aarch64.
_STORED = {
    10.0: "1fbfc79ec220a1f70dc5be3e43c319a32fec6a28594109d29c8e0b860620fce4",
    25.0: "88d86eb0573e95747419db50dde645fc42972ff09cdf62e9315cf2aa543384e8",
    29.97: "22f89681c4afdb4e1300c10299a01b7d1d6cf188cf9f5a198fc894d2c2f17ef6",
}


@pytest.mark.parametrize("hz", _WINDOWS)
def test_the_bits_are_the_stored_ones(hz):
    """The input is integers divided by 8 and one place: no random generator and no ``sin`` is part of the claim."""
    i = np.arange(240)
    path = np.where(i < 150, i * i // 48, 150 * 150 // 48)  # a run that gets faster, then a rest
    keep = np.flatnonzero((i % 17 != 5) & ~((i >= 90) & (i < 125)))  # single missing rows and one long gap
    frames = pd.concat(
        [
            _track(path[keep] / 8, (400 - path[keep] // 3) / 8, hz, frame_id=keep),
            _track((2 * i) / 8, np.full(240, 33.3), hz, player_id="p2"),
            _track((840 - 3 * i) / 8, (i * (240 - i) // 90) / 8, hz, player_id="ball", is_ball=True),
            _track(path[:4] / 8, path[:4] / 8, hz, player_id="p3"),  # shorter than each window
        ],
        ignore_index=True,
    )
    out = _derived(frames)
    assert set(out["velocity_source"].dropna()) == {"savgol_centred", "one_sided_fit", "finite_difference"}
    assert (out["speed"] == 0.0).any() and (out["speed"] > 1.0).any()
    digest = hashlib.sha256()
    for column in ("x_smoothed", "y_smoothed", "vx", "vy", "speed", "accel_x", "accel_y", "accel"):
        values = out[column].to_numpy()
        assert values.dtype == np.float32
        assert np.isfinite(values).mean() > 0.8, column
        # the sign bit of a missing value is the processor's own, and no claim
        digest.update(np.where(np.isnan(values), np.float32(np.nan), values).tobytes())
    assert digest.hexdigest() == _STORED[hz]
