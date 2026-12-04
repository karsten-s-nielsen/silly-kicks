"""Oracle of the win-probability fit split (refit spec 5.8b and 9): the ``folds`` stage (one unit per GroupKFold
fold) plus the ``fit`` stage give the same bundle -- every file, byte for byte (the weights, ``metrics.json``, the
model card) -- as the one-unit fit, on corpora of 1, 2, 3, 6 and 13 matches (fewer matches than folds, the
two-fold edge, the five-fold case) and with the units run in a shuffled order.
"""

from __future__ import annotations

import pytest

from scripts import train_win_probability as T
from scripts.oracles import win_probability_fit as W
from tests.oracles._reference.win_probability_fit import fit_work_reference


def _ctx(pooled):
    return W.context(pooled)


def _split_run(pooled, *, shuffle: bool = False) -> dict:
    return W.split_files(pooled, W.COMPLETION_ORDER if shuffle else None)


@pytest.mark.parametrize("n_matches", [1, 2, 3, 6, 13])
def test_the_split_fit_equals_the_one_unit_fit(n_matches):
    from tests.scripts.test_train_win_probability import _synthetic_corpus

    pooled = _synthetic_corpus(n_matches)
    old = dict(fit_work_reference("only", _ctx(pooled)).files)
    new = _split_run(pooled)
    assert sorted(old) == sorted(new)
    for name in old:
        assert old[name] == new[name], name
    assert _split_run(pooled, shuffle=True) == new  # the reduce orders the folds, not the run


def test_the_in_process_calibration_equals_the_reference():
    from tests.oracles._reference.win_probability_fit import calibration_metrics_reference
    from tests.scripts.test_train_win_probability import _synthetic_corpus

    pooled = _synthetic_corpus(9)
    pooled = T._attach_strength(pooled, T.chronological_strength(pooled))
    games = T._games_frame(pooled)
    from silly_kicks.win_probability import WinProbabilityParams

    params = WinProbabilityParams.default()
    assert T.calibration_metrics(pooled, games, params) == calibration_metrics_reference(pooled, games, params)


def test_the_fit_reads_the_folds_stage():
    assert [st.name for st in T.PIPELINE.stages] == ["refs", "extract", "folds", "fit"]
    fit = next(st for st in T.PIPELINE.stages if st.name == "fit")
    assert "folds" in fit.needs


def test_the_oracle_has_teeth():
    from tests.scripts.test_train_win_probability import _synthetic_corpus

    pooled = _synthetic_corpus(6)
    ctx = _ctx(pooled)
    results = {str(k): T._fold_work(str(k), ctx) for k in range(1, T._N_FOLD_UNITS + 1)}
    folds = T._folds_reduce(results, ctx)
    folds.loc[0, "pred"] = folds["pred"].to_numpy(dtype=float)[0] * (1 + 1e-12)
    ctx.outputs["folds"] = folds
    assert (
        dict(T._fit_work("only", ctx).files)["metrics.json"]
        != dict(fit_work_reference("only", _ctx(pooled)).files)["metrics.json"]
    )
