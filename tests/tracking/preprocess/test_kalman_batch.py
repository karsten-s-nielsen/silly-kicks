"""The H10 speed-up (spec 3.3): a batch of series through ``kalman_ca_many`` gives each series the bits that the series
gives alone.

The batched pass stacks the series left-aligned on one step axis and runs each step's predict, update and smoother as
one ``np.matmul`` over the stack. A series must not see its neighbours: another length, another detection mask or a
gap must leave its bits as they are when it runs alone. Each case fails when the stack leaks between series (a wrong
alignment, an update applied on a missed step, or a smoother step past a series' end).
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


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


@pytest.mark.parametrize("chunk", [1, 3, 16])
def test_a_batch_gives_each_series_its_own_bits(chunk):
    cfg = PreprocessConfig.default()
    batched = kalman_ca_many(SERIES, 0.04, cfg, chunk=chunk)
    assert len(batched) == len(SERIES)
    for z, got in zip(SERIES, batched, strict=True):
        alone = kalman_ca_many([z], 0.04, cfg)[0]
        for field in dataclasses.fields(got):
            np.testing.assert_array_equal(_bits(getattr(got, field.name)), _bits(getattr(alone, field.name)))
