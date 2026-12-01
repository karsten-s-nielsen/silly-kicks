"""Oracle of the per-point xT lookup (refit spec 5.8b and 9, the cover-shadow family's hot callee): the array form of
``values_at_points`` equals the reference (two pandas Series per call) bit for bit, on random points, NaN and infinite
coordinates, points off the pitch, exact cell and pitch boundaries, and every grid shape the library fits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.xthreat import ExpectedThreat
from silly_kicks.xthreat._physical import values_at_points
from tests.oracles._family_run import PROVIDERS, assert_family_equals_reference_run, has_value, provider_inputs
from tests.oracles._reference.xt_values_at_points import values_at_points_reference


def _model(n_cols: int, n_rows: int) -> ExpectedThreat:
    xt = ExpectedThreat(l=n_cols, w=n_rows)
    xt.xT = np.random.default_rng(n_cols * 100 + n_rows).random((n_rows, n_cols))
    return xt


def _points():
    rng = np.random.default_rng(3)
    x = rng.uniform(-10.0, 115.0, 4000)
    y = rng.uniform(-10.0, 78.0, 4000)
    edges_x = np.array([0.0, -0.0, 105.0, 104.999999, 52.5, 6.5625, 1e-12, -1e-12, np.nan, np.inf, -np.inf, 3.0])
    edges_y = np.array([0.0, 68.0, -0.0, 67.999999, 34.0, 5.6666667, np.nan, 1.0, 2.0, 3.0, np.inf, -np.inf])
    return np.concatenate([x, edges_x]), np.concatenate([y, edges_y])


@pytest.mark.parametrize(("n_cols", "n_rows"), [(16, 12), (12, 8), (105, 68), (1, 1)])
def test_the_lookup_equals_the_reference(n_cols, n_rows):
    model = _model(n_cols, n_rows)
    x, y = _points()
    assert first_difference(values_at_points_reference(model, x, y), values_at_points(model, x, y)) is None
    sx, sy = pd.Series(x), pd.Series(y)  # Series inputs, as the families pass them
    assert first_difference(values_at_points_reference(model, sx, sy), values_at_points(model, sx, sy)) is None
    for i in range(0, len(x), 97):  # the scalar-per-call shape of the cover-shadow loop
        a = values_at_points_reference(model, x[i : i + 1], y[i : i + 1])
        assert first_difference(a, values_at_points(model, x[i : i + 1], y[i : i + 1])) is None


def test_the_refusals_are_the_reference_ones():
    for bad in (None, "variant", ExpectedThreat()):
        with pytest.raises(Exception) as old:
            values_at_points_reference(bad, np.array([1.0]), np.array([1.0]))
        with pytest.raises(type(old.value)):
            values_at_points(bad, np.array([1.0]), np.array([1.0]))
    zero = ExpectedThreat()
    assert (
        first_difference(
            values_at_points_reference(zero, np.array([1.0]), np.array([1.0]), require_fitted=False),
            values_at_points(zero, np.array([1.0]), np.array([1.0]), require_fitted=False),
        )
        is None
    )


def test_the_oracle_has_teeth():
    model = _model(16, 12)
    x, y = _points()
    new = values_at_points(model, x, y)
    new[0] = np.nextafter(new[0], np.inf)
    assert first_difference(values_at_points_reference(model, x, y), new) is not None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_cover_shadow_family_equals_the_reference_run(provider, monkeypatch):
    import silly_kicks.xthreat

    out = assert_family_equals_reference_run(
        monkeypatch,
        provider_inputs(provider),
        "add_cover_shadows",
        [(silly_kicks.xthreat, "values_at_points", values_at_points_reference)],
        value_column="blocking_score",
    )
    assert has_value(out, "blocking_score")
