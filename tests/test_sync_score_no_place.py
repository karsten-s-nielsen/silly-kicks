"""An action with no period or no time has no sync score (ADR-141, line B).

It links to no frame (ADR-141, Part 2), so its share of good links is missing, as its ``sync_score_min`` and
``sync_score_mean`` are. Every other action keeps the scores of the complete input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.utils import add_sync_score, link_actions_to_frames
from tests._prod_fixtures import make_single_game_inputs

_COLUMNS = ["sync_score_min", "sync_score_mean", "sync_score_high_quality_frac"]


@pytest.mark.parametrize("column", ["time_seconds", "period_id"])
def test_an_action_with_no_period_or_time_has_no_sync_score(column):
    actions, frames = make_single_game_inputs()
    links, _ = link_actions_to_frames(actions, frames, on_low_coverage="ignore")
    complete = add_sync_score(actions, links)
    r = len(actions) // 3
    assert complete[_COLUMNS].iloc[r].notna().all()  # non-vacuous: R has a score in the complete input
    broken = actions.assign(**{column: actions[column].astype("float64")})
    broken.loc[broken.index[r], column] = np.nan
    broken_links, _ = link_actions_to_frames(broken, frames, on_low_coverage="ignore")
    got = add_sync_score(broken, broken_links)
    assert got[_COLUMNS].iloc[r].isna().all()
    keep = np.arange(len(actions)) != r
    pd.testing.assert_frame_equal(
        got[_COLUMNS][keep].reset_index(drop=True), complete[_COLUMNS][keep].reset_index(drop=True)
    )
