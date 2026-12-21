"""The H10 speed-up (spec 3.3): a batch of series through ``kalman_ca_many`` gives each series the values that the
series gives alone, within an absolute 1e-10, with the same missing places (the owner's decision 103).

The batched pass stacks the series left-aligned on one step axis and runs each step's predict, update and smoother as
one ``np.matmul`` over the stack. A series must not see its neighbours: another length, another detection mask or a
gap must leave its values as they are when it runs alone. A case fails when the stack leaks between series by a wrong
alignment or by an update applied on a missed step (each red with its mutant). A smoother step past a series' end
changes no output: those steps are pure predictions, so their correction is exactly 0, and no output test sees it.

Why a bound and not equal bits: a BLAS kernel can sum a stacked product in another order by where the row sits in
memory. numpy 1.26 with OpenBLAS on its generic kernel does so at the mat-vec product of the smoother. Equal bits were
measured with numpy 2.4.4 on the default kernel, numpy 2.5.5 on five kernels, and numpy 1.26.4 on the Sandybridge,
Haswell and Zen kernels. The largest difference seen there is 2.2e-13 (acceleration; 8 series of up to 45,000
frames; numpy 1.26.4, OpenBLAS 0.3.23 on its Prescott kernel), so 1e-10 leaves a margin of about 450.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from silly_kicks.tracking.preprocess import PreprocessConfig
from silly_kicks.tracking.preprocess._kalman import kalman_ca_many


def _series(seed: int, n: int, gaps: list[int]) -> np.ndarray:
    z = np.cumsum(np.random.default_rng(seed).normal(0.0, 0.3, n)) + 50.0
    z[gaps] = np.nan
    return z


SERIES = [  # different lengths, masks and gaps; one too short to filter (fewer than 3 valid samples)
    _series(0, 40, [3, 4, 5]),
    _series(1, 25, []),
    _series(2, 60, [0, 10, 59]),
    _series(3, 2, []),
    _series(4, 33, list(range(5, 30))),
    _series(5, 7, [6]),
]


ATOL = 1e-10


@pytest.mark.parametrize("chunk", [1, 3, 16])
def test_a_batch_gives_each_series_its_values_within_the_bound(chunk):
    cfg = PreprocessConfig.default()
    batched = kalman_ca_many(SERIES, 0.04, cfg, chunk=chunk)
    assert len(batched) == len(SERIES)
    for z, got in zip(SERIES, batched, strict=True):
        alone = kalman_ca_many([z], 0.04, cfg)[0]
        for field in dataclasses.fields(got):
            g, a = getattr(got, field.name), getattr(alone, field.name)
            np.testing.assert_array_equal(np.isnan(g), np.isnan(a), err_msg=field.name)
            np.testing.assert_allclose(g, a, rtol=0.0, atol=ATOL, equal_nan=True, err_msg=field.name)
