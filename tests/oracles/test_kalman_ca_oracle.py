"""Oracle of the batched Kalman (refit spec 5.8b and 9; owner ruling 2026-11-21: batched numpy in place of the
numba kernel, which was not bitwise): ``kalman_ca`` -- now one series through the batched forward pass and RTS
smoother -- and ``kalman_ca_many`` (series of any lengths, stacked) equal the per-series reference bit for bit on
every output, on NaN runs, a long gap, a single sample, fewer than three valid samples, leading and trailing NaN and
mixed lengths; and ``smooth_frames`` + ``derive_velocities`` (the two callers, now one batched Kalman per frame set)
equal the reference callers on the provider fixtures, for the Kalman and the savgol method (the Kalman always runs for
the uncertainty columns). Production scale: every staged match on the DGX (``scripts/oracles/kalman_ca.py``).
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking.preprocess import PreprocessConfig, _kalman, derive_velocities, smooth_frames
from silly_kicks.tracking.preprocess._kalman import kalman_ca, kalman_ca_many
from tests.oracles import _family_run
from tests.oracles._reference import kalman_ca as reference

_FIELDS = ("pos", "vel", "acc", "pos_var", "vel_var", "acc_var")
_DT = 1.0 / 25.0


def _tuple(out) -> tuple:
    return tuple(getattr(out, f) for f in _FIELDS)


def _series() -> list[np.ndarray]:
    rng = np.random.default_rng(10)
    walk = np.cumsum(rng.normal(0, 0.05, 400)) + 30.0
    out = [walk.copy()]
    gapped = walk.copy()
    gapped[120:260] = np.nan  # a long occlusion
    out.append(gapped)
    runs = walk.copy()
    runs[rng.random(400) < 0.2] = np.nan  # scattered NaN runs
    out.append(runs)
    edges = walk.copy()
    edges[:17] = np.nan
    edges[-9:] = np.nan  # leading and trailing NaN
    out.append(edges)
    out += [np.array([12.5]), np.array([np.nan, 3.0, np.nan]), np.array([1.0, 2.0]), np.array([1.0, np.nan, 2.0, 4.0])]
    out += [walk[: int(n)] for n in rng.integers(3, 400, 8)]  # mixed lengths
    return out


@pytest.mark.parametrize("config", [PreprocessConfig.default(), None])
def test_one_series_equals_the_reference(config):
    for z in _series():
        old = _tuple(reference.kalman_ca(z, _DT, config))
        new = _tuple(kalman_ca(z, _DT, config))
        assert first_difference(old, new) is None, len(z)


@pytest.mark.parametrize("chunk", [1, 3, 16])
def test_the_stacked_series_equal_the_reference(chunk):
    series = _series()
    many = kalman_ca_many(series, _DT, PreprocessConfig.default(), chunk=chunk)
    assert len(many) == len(series)
    for z, new in zip(series, many, strict=True):
        assert first_difference(_tuple(reference.kalman_ca(z, _DT)), _tuple(new)) is None, len(z)


@pytest.mark.parametrize("provider", _family_run.PROVIDERS)
@pytest.mark.parametrize("method", ["kalman", "savgol"])
def test_the_callers_equal_the_reference_callers(provider, method):
    from tests.tracking._provider_inputs import load_provider_frames

    raw = load_provider_frames(provider)
    old = reference.derive_velocities(reference.smooth_frames(raw, method=method))
    new = derive_velocities(smooth_frames(raw, method=method))
    assert first_difference(old, new) is None
    assert new["pos_var"].notna().any()  # non-vacuous: the Kalman ran


def test_derive_velocities_runs_one_batched_kalman_per_frame_set(monkeypatch):
    from tests.tracking._provider_inputs import load_provider_frames

    calls = {"stacks": 0, "series": 0}
    real = _kalman._kalman_ca_stack

    def counting(zs, dt, cfg):
        calls["stacks"] += 1
        calls["series"] += len(zs)
        return real(zs, dt, cfg)

    monkeypatch.setattr(_kalman, "_kalman_ca_stack", counting)
    smoothed = smooth_frames(load_provider_frames("skillcorner"), method="savgol")
    derive_velocities(smoothed)
    n_groups = smoothed.groupby(["game_id", "period_id", "is_ball", "player_id"], dropna=False).ngroups
    assert 0 < calls["stacks"] < calls["series"] <= 2 * n_groups  # stacked: fewer passes than series


def test_the_oracle_has_teeth():
    z = _series()[2]
    new = _tuple(kalman_ca(z, _DT))
    new[3][5] = np.nextafter(new[3][5], np.inf)
    assert first_difference(_tuple(reference.kalman_ca(z, _DT)), new) is not None
