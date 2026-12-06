"""Oracle of the elastic-sync alignment kernel (refit spec 5.8b and 9): the numba Needleman-Wunsch fill equals the
pure-Python reference (the same additions and comparisons in the same order) on random score matrices with ties,
zeros and degenerate shapes, and on the score matrices `align_events_to_frames` builds for its alignable fixtures; the
numpy switch runs the reference loop.
"""

from __future__ import annotations

import numpy as np
import pytest

from silly_kicks.tracking import _elastic_sync
from silly_kicks.tracking._elastic_sync import ElasticSyncParams, _needleman_wunsch
from tests.oracles._family_run import assert_family_equals_reference_run, has_value
from tests.oracles._reference.needleman_wunsch import needleman_wunsch_reference

PARAMS = (ElasticSyncParams(), ElasticSyncParams(repeat_penalty=-0.05, event_gap_penalty=-0.2))


def _matrices():
    rng = np.random.default_rng(7)
    out = [np.zeros((0, 4)), np.zeros((3, 0)), np.zeros((1, 1)), np.ones((1, 1)), np.zeros((4, 6))]
    for _ in range(300):
        m, n = int(rng.integers(1, 25)), int(rng.integers(1, 40))
        sm = rng.random((m, n))
        sm[rng.random((m, n)) < 0.3] = 0.0  # gated pairs
        if rng.random() < 0.3:
            sm = np.round(sm, 1)  # ties
        out.append(sm)
    return out


@pytest.mark.parametrize("params", PARAMS)
def test_the_kernel_equals_the_reference_on_random_matrices(params, monkeypatch):
    monkeypatch.delenv("SILLY_KICKS_ELASTIC_SYNC_FORCE_NUMPY", raising=False)
    for sm in _matrices():
        assert _needleman_wunsch(sm, params=params) == needleman_wunsch_reference(sm, params=params), sm.shape


def test_the_kernel_equals_the_reference_on_the_alignment_fixtures(monkeypatch):
    from tests.tracking.test_elastic_sync import _make_alignable

    seen: list[np.ndarray] = []
    real = _elastic_sync._needleman_wunsch

    def capture(sm, *, params):
        seen.append(np.array(sm, dtype=float))
        return real(sm, params=params)

    monkeypatch.setattr(_elastic_sync, "_needleman_wunsch", capture)
    for offset, period, rate in ((0, 1, 25), (7, 2, 25), (0, 1, 10)):
        frames, actions = _make_alignable(frame_offset=offset, period_id=period, frame_rate=rate)
        _elastic_sync.align_events_to_frames(actions, frames)
    assert seen  # non-vacuous
    for sm in seen:
        assert real(sm, params=ElasticSyncParams()) == needleman_wunsch_reference(sm, params=ElasticSyncParams())


def test_the_numpy_switch_runs_the_reference_loop(monkeypatch):
    monkeypatch.setenv("SILLY_KICKS_ELASTIC_SYNC_FORCE_NUMPY", "1")
    from silly_kicks.tracking import _elastic_sync_numba

    def refuse(*a, **k):
        raise AssertionError("the numba fill ran under the numpy switch")

    monkeypatch.setattr(_elastic_sync_numba, "_nw_fill_numba", refuse)
    for sm in _matrices()[:40]:
        assert _needleman_wunsch(sm, params=PARAMS[0]) == needleman_wunsch_reference(sm, params=PARAMS[0])


def test_the_oracle_has_teeth():
    sm = np.array([[0.9, 0.1], [0.1, 0.9]])
    flipped = sm.copy()
    flipped[0, 0] = 0.0
    assert needleman_wunsch_reference(sm, params=PARAMS[0]) != _needleman_wunsch(flipped, params=PARAMS[0])


@pytest.mark.parametrize(("offset", "period", "rate"), [(0, 1, 25), (7, 2, 25), (0, 1, 10)])
def test_the_elastic_sync_family_equals_the_reference_run(offset, period, rate, monkeypatch):
    from tests.tracking.test_elastic_sync import _make_alignable

    frames, actions = _make_alignable(frame_offset=offset, period_id=period, frame_rate=rate)
    frames = frames.assign(is_goalkeeper=False, source_provider="synthetic")  # the producer's frame contract
    monkeypatch.delenv("SILLY_KICKS_ELASTIC_SYNC_FORCE_NUMPY", raising=False)
    out = assert_family_equals_reference_run(
        monkeypatch,
        (actions, frames),
        "add_elastic_sync",
        [(_elastic_sync, "_needleman_wunsch", needleman_wunsch_reference)],
        value_column="elastic_frame_id",
    )
    assert has_value(out, "elastic_frame_id")
