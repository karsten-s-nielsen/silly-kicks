"""ADR-141, the training path: a row whose time-window label is not known is missing, and VAEP.fit leaves it out."""

import pandas as pd
import pytest

from silly_kicks.spadl.utils import add_names
from silly_kicks.vaep import VAEP
from silly_kicks.vaep import labels as lab


@pytest.mark.parametrize(
    ("column", "row", "lost"),
    [("period_id", 5, {"scores": 1, "concedes": 1}), ("time_seconds", 2, {"scores": 1, "concedes": 0})],
)
def test_the_fit_leaves_out_a_row_with_no_label_and_counts_it(game, actions, column, row, lost):
    """A row with no period has no time-window label (``<NA>``). A row with no time has the label that each of its
    places gives: row 2 has no sure ``scores``. A row with no label is no training example: the fit leaves it out,
    counts it and says so. Before the form, the learner raised with no cause named."""
    v = VAEP()
    X = v.compute_features(game, actions)
    broken = add_names(actions.assign(**{column: actions[column].astype("float64").mask(actions.index == row)}))
    y = pd.concat([lab.scores(broken, window="time"), lab.concedes(broken, window="time")], axis=1)
    assert y.loc[row].isna().astype(int).to_dict() == lost  # the precondition: R has no label
    assert y.drop(index=row).notna().all(axis=None)  # and every other row has one
    with pytest.warns(UserWarning, match="label 'scores' is missing for 1 row"):
        v.fit(X, y, random_state=0)
    assert v.n_rows_without_label_ == lost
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
