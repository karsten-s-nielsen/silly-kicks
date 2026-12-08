"""H15 (spec 3.3): the numba Needleman-Wunsch fill equals the numpy fill bit for bit, and its family switch works.

Both fills stay in the tree: ``_nw_fill_numpy`` is ``main``'s loop, moved unchanged, and ``_nw_fill_numba`` mirrors it
statement for statement. The scores sit on a grid of quarters with quarter penalties, so many cells tie: a reversed
tie rule (``>=`` for ``>``) in either fill changes a back-pointer and fails the first test. The second test fails when
the family leaves the registry or its switch no longer selects the numpy fill.
"""

from __future__ import annotations

import numpy as np
import pytest

from silly_kicks import backends
from silly_kicks.tracking import _elastic_sync
from silly_kicks.tracking._elastic_sync_numba import _nw_fill_numba
from tests._perf_structural import call_counter


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (1, 1), (4, 4), (5, 9), (9, 5)])
def test_the_numba_fill_equals_the_numpy_fill(shape):
    sm = np.random.default_rng(shape[0] * 10 + shape[1]).integers(0, 5, size=shape) / 4.0
    want = _elastic_sync._nw_fill_numpy(sm, -0.25, -0.25, -0.5)
    got = _nw_fill_numba(sm, -0.25, -0.25, -0.5)
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


def test_the_family_switch_selects_the_numpy_fill(monkeypatch):
    assert "ELASTIC_SYNC" in backends.FAMILIES
    assert "ELASTIC_SYNC" in backends.backend_report()
    monkeypatch.setenv("SILLY_KICKS_ELASTIC_SYNC_FORCE_NUMPY", "1")
    calls = call_counter(monkeypatch, _elastic_sync, "_nw_fill_numpy")
    _elastic_sync._nw_fill(np.zeros((2, 2)), -0.25, -0.25, -0.5)
    assert calls["n"] == 1
