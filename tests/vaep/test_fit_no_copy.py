"""`VAEP.fit` makes no copy of a complete feature table (ADR-141).

The fit form leaves out a row whose label is missing. For a complete input it must not copy the feature table to do
so. The learner here keeps nothing, so the traced peak of the call is the memory of the fit's own split. The bound
lies between the measured peak of the form and the peak with one more copy of the table (the build of 2026-12-09
13:51Z), on both pandas majors: ``_PEAK_BOUND`` times the table's size.
"""

from __future__ import annotations

import tracemalloc

import pandas as pd

from silly_kicks.vaep import VAEP
from silly_kicks.vaep.learners import _LEARNER_REGISTRY

#: The fixture's 48 actions are tiled to this many copies, so that the table outweighs the fit's fixed memory.
_TILES = 200
#: Measured (M, 9,600 rows): the form peaks at 1.52 times the table under pandas 2 and 1.05 under pandas 3; one more
#: copy adds about 1.0 (3.08 on the build of 13:51Z under pandas 2). Under pandas 3 that build's copy is deferred by
#: copy-on-write and costs no memory (1.06), so the bound fails it under pandas 2 only.
_PEAK_BOUND = 1.8


class _KeepsNothing:
    """A fitted model that holds no reference to its training data."""


def test_the_fit_of_a_complete_input_makes_no_copy_of_the_feature_table(game, actions, monkeypatch):
    monkeypatch.setitem(_LEARNER_REGISTRY, "keep_nothing", lambda *args: _KeepsNothing())
    v = VAEP()
    features, labels = v.compute_features(game, actions), v.compute_labels(game, actions)
    X = pd.concat([features] * _TILES, ignore_index=True)
    y = pd.concat([labels] * _TILES, ignore_index=True)
    assert y.notna().all().all()  # non-vacuous: a complete input
    size = int(X.memory_usage(index=True, deep=True).sum())
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        v.fit(X, y, learner="keep_nothing", random_state=0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started:
            tracemalloc.stop()
    assert peak - before <= _PEAK_BOUND * size, f"the fit's peak is {(peak - before) / size:.3f} times the table"
