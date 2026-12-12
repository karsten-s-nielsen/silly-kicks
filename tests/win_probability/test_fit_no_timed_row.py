"""ADR-141, refusal (i) of 6.11: `WinProbabilityModel.fit` with no row that has a period and a time names that cause.

The other side of the band: a table where one game has no timed row and the other game is complete fits as the
complete game alone, with no refusal.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from silly_kicks.win_probability import WinProbabilityModel, WinProbabilityParams

_CAUSE = "no row has a period_id and a time_seconds"


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
def test_the_fit_with_no_timed_row_names_the_cause(sample_two_match_actions, sample_games, column):
    actions = sample_two_match_actions.assign(**{column: np.nan})
    with pytest.raises(ValueError, match=_CAUSE):
        WinProbabilityModel(params=WinProbabilityParams.default()).fit(actions, games=sample_games)


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
def test_a_game_with_no_timed_row_leaves_the_fit_to_the_complete_game(sample_two_match_actions, sample_games, column):
    actions = sample_two_match_actions.copy()
    other = (actions["game_id"] == "g2").to_numpy()
    actions[column] = actions[column].astype("float64").where(~other, np.nan)
    model = WinProbabilityModel(params=WinProbabilityParams.default()).fit(actions, games=sample_games)
    alone = WinProbabilityModel(params=WinProbabilityParams.default()).fit(
        sample_two_match_actions[~other].reset_index(drop=True), games=sample_games
    )
    assert np.array_equal(model._beta, alone._beta)
    assert model._intercept == alone._intercept


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
def test_the_fit_counts_the_game_that_it_leaves_out(sample_two_match_actions, sample_games, column):
    """ADR-141, the mark: the game with no timed row is left out, and one warning counts it."""
    actions = sample_two_match_actions.copy()
    other = (actions["game_id"] == "g2").to_numpy()
    actions[column] = actions[column].astype("float64").where(~other, np.nan)
    with pytest.warns(UserWarning, match=_COUNT):
        WinProbabilityModel(params=WinProbabilityParams.default()).fit(actions, games=sample_games)


def test_the_complete_fit_counts_no_game(sample_two_match_actions, sample_games):
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        WinProbabilityModel(params=WinProbabilityParams.default()).fit(sample_two_match_actions, games=sample_games)
    assert not [w for w in got if "left out" in str(w.message)]


_COUNT = (
    r"^WinProbabilityModel\.fit: 1 game\(s\) have no period_id or no time_seconds at their end, so they are left out\.$"
)
