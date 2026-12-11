"""A table in which no action has a period or a time has no possession (ADR-141), so rest defense scores no sample.

Each action is dropped as not in possession; the call returns and conserves its rows. With such a table the owner's
groupby has no group, and its empty transform raised a pandas error before the form read it on the table's index.
"""

from __future__ import annotations

import numpy as np
import pytest

from silly_kicks.restdefense._compute import compute_rest_defense
from tests.restdefense._fixtures import make_rest_defense_fixture


@pytest.mark.parametrize("column", ["time_seconds", "period_id"])
def test_a_table_with_no_placed_action_scores_no_sample(column):
    actions, frames = make_rest_defense_fixture()
    _, complete = compute_rest_defense(actions, frames)
    assert complete.n_frames_scored > 0  # non-vacuous: the complete input scores samples
    samples, report = compute_rest_defense(actions.assign(**{column: np.nan}), frames)
    assert len(samples) == 0
    assert report.n_frames_scored == 0
    assert report.n_frames_in == len(actions)
    assert report.drop_reasons.get("not_in_possession") == len(actions)
