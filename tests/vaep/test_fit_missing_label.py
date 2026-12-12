"""ADR-141, the training path: a row with no time or no period has no time-window label, and VAEP.fit leaves it out."""

import pandas as pd
import pytest

from silly_kicks.spadl.utils import add_names
from silly_kicks.vaep import VAEP
from silly_kicks.vaep import labels as lab


@pytest.mark.parametrize("column", ["time_seconds", "period_id"])
def test_the_fit_leaves_out_a_row_with_no_label_and_counts_it(game, actions, column):
    """A label function gives a row with no time or no period no time-window label (``<NA>``). That row is no training
    example: the fit leaves it out, counts it and says so. Before the form, the learner raised with no cause named."""
    v = VAEP()
    X = v.compute_features(game, actions)
    broken = add_names(actions.assign(**{column: actions[column].astype("float64").mask(actions.index == 5)}))
    y = pd.concat([lab.scores(broken, window="time"), lab.concedes(broken, window="time")], axis=1)
    assert y.loc[[5]].isna().all(axis=None)  # the precondition: R has no label
    assert y.drop(index=5).notna().all(axis=None)  # and every other row has one
    with pytest.warns(UserWarning, match="label 'scores' is missing for 1 row"):
        v.fit(X, y, random_state=0)
    assert v.n_rows_without_label_ == {"scores": 1, "concedes": 1}
    assert v._estimate_probabilities(X).notna().all(axis=None)  # each model is fitted and scores every row


def test_the_fit_of_a_complete_input_gives_each_label_s_learner_one_table_and_copies_none(game, actions, monkeypatch):
    """ADR-141 costs a complete input nothing: with every label present, the fit masks no row, so each label's learner
    reads the same train table and the same validation table (one object each, as on 4.154.0)."""
    from silly_kicks.vaep import base

    seen = []

    def spy(x, y, eval_set, tree_params, fit_params):
        seen.append((x, eval_set[0][0]))
        return None

    monkeypatch.setitem(base._LEARNER_REGISTRY, "spy", spy)
    v = VAEP()
    X = v.compute_features(game, actions)
    y = v.compute_labels(game, actions)
    assert y.notna().all(axis=None)  # the precondition: a complete input
    v.fit(X, y, learner="spy", random_state=0)
    assert len(seen) == len(y.columns) == 2
    assert seen[0][0] is seen[1][0]  # one train table for both labels
    assert seen[0][1] is seen[1][1]  # one validation table for both labels
