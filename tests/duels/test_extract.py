"""extract_duels -- native (sportec winner/loser) + derived (tackle/take_on adjacency) + conservation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.duels import compute_duel_ratings
from silly_kicks.duels._extract import extract_duels
from silly_kicks.typed_ids import to_typed_ids

_TACKLE, _TAKE_ON = 9, 7
_SUCCESS, _FAIL = 1, 0


def _actions(rows: list[dict]) -> pd.DataFrame:
    base = {
        "game_id": 1,
        "period_id": 1,
        "action_id": 0,
        "time_seconds": 0.0,
        "team_id": 10,
        "player_id": 100,
        "type_id": _TAKE_ON,
        "result_id": _SUCCESS,
    }
    return to_typed_ids(pd.DataFrame([{**base, **r, "action_id": i} for i, r in enumerate(rows)]))


def test_native_extraction_preferred():
    a = _actions(
        [
            {
                "type_id": _TACKLE,
                "player_id": 100,
                "team_id": 10,
                "tackle_winner_player_id": 100,
                "tackle_winner_team_id": 10,
                "tackle_loser_player_id": 200,
                "tackle_loser_team_id": 20,
            },
        ]
    )
    games, report = extract_duels(a)
    assert report.labeling_strategy == "native"
    assert len(games) == 1 and report.n_native == 1
    g = games[0]
    assert g.winner_player == "100" and g.loser_player == "200" and g.source == "native"
    assert g.winner_team == "10" and g.loser_team == "20"


def test_native_row_without_winner_is_not_a_duel():
    a = _actions(
        [
            {
                "type_id": _TACKLE,
                "tackle_winner_player_id": 100,
                "tackle_loser_player_id": 200,
                "tackle_winner_team_id": 10,
                "tackle_loser_team_id": 20,
            },
            {
                "type_id": _TACKLE,
                "tackle_winner_player_id": pd.NA,
                "tackle_loser_player_id": pd.NA,
                "tackle_winner_team_id": pd.NA,
                "tackle_loser_team_id": pd.NA,
            },
        ]
    )
    games, report = extract_duels(a)
    assert len(games) == 1 and report.n_candidate == 1  # the NA-winner tackle is skipped


def test_derived_tackle_wins():
    a = _actions(
        [
            {"type_id": _TACKLE, "player_id": 100, "team_id": 10, "result_id": _SUCCESS, "time_seconds": 5.0},
            {"type_id": _TAKE_ON, "player_id": 200, "team_id": 20, "result_id": _FAIL, "time_seconds": 5.1},
        ]
    )
    games, report = extract_duels(a)
    assert report.labeling_strategy == "derived"
    assert len(games) == 1
    g = games[0]
    assert g.winner_player == "100" and g.loser_player == "200" and g.source == "derived"


@pytest.mark.parametrize("mark", [None, np.nan, pd.NA], ids=["None", "nan", "NA"])
def test_a_missing_team_has_one_mark(mark):
    row = {"type_id": _TACKLE, "player_id": "100", "team_id": "10", "tackle_winner_player_id": "100"}
    row |= {"tackle_winner_team_id": "10", "tackle_loser_player_id": "200", "game_id": "1"}
    actions = _actions([row]).assign(tackle_loser_team_id=pd.Series([mark], dtype=object))
    (duel,), _ = extract_duels(actions)
    assert np.isnan(duel.loser_team)  # None and pd.NA give a TypeError here


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
@pytest.mark.parametrize("spelling", [np.nan, None, pd.NA], ids=["nan", "none", "pd_na"])
def test_an_action_with_no_period_or_no_time_forms_no_duel(column, spelling):
    """Line C1 (ADR-141): an action with no period or no time has no place in the time order, so it is no neighbour
    of another row. The duels are those of the input without it, with one warning."""
    complete = _actions(
        [
            {"type_id": _TACKLE, "player_id": 100, "team_id": 10, "result_id": _SUCCESS, "time_seconds": 5.0},
            {"type_id": _TAKE_ON, "player_id": 200, "team_id": 20, "result_id": _FAIL, "time_seconds": 5.1},
            {"type_id": _TACKLE, "player_id": 300, "team_id": 10, "result_id": _SUCCESS, "time_seconds": 59.0},
            {"type_id": _TAKE_ON, "player_id": 400, "team_id": 20, "result_id": _FAIL, "time_seconds": 60.0},
        ]
    )
    r = 2  # the tackle at 59 s; the take-on at 60 s is the last row of the period
    without = complete.drop(index=r).reset_index(drop=True)
    want = extract_duels(without)[0]
    assert extract_duels(complete)[0] != want  # non-vacuity: R's duel is a duel of the complete input
    acts = complete.astype({column: object})
    acts.loc[r, column] = spelling
    with pytest.warns(UserWarning, match="extract_duels: 1 row"):
        got = extract_duels(acts)[0]
    assert got == want


def test_derived_takeon_wins():
    a = _actions(
        [
            {"type_id": _TAKE_ON, "player_id": 200, "team_id": 20, "result_id": _SUCCESS, "time_seconds": 5.0},
            {"type_id": _TACKLE, "player_id": 100, "team_id": 10, "result_id": _FAIL, "time_seconds": 5.1},
        ]
    )
    games, _ = extract_duels(a)
    assert len(games) == 1 and games[0].winner_player == "200" and games[0].loser_player == "100"


def test_derived_indeterminate_excluded_and_counted():
    a = _actions(
        [
            {"type_id": _TACKLE, "player_id": 100, "team_id": 10, "result_id": _SUCCESS, "time_seconds": 5.0},
            {"type_id": _TAKE_ON, "player_id": 200, "team_id": 20, "result_id": _SUCCESS, "time_seconds": 5.1},
        ]
    )
    games, report = extract_duels(a)
    assert len(games) == 0
    assert report.n_excluded == 1 and report.n_candidate == 1
    assert report.n_native + report.n_derived + report.n_excluded == report.n_candidate


def test_derived_same_team_is_not_a_duel():
    a = _actions(
        [
            {"type_id": _TACKLE, "player_id": 100, "team_id": 10, "result_id": _SUCCESS, "time_seconds": 5.0},
            {"type_id": _TAKE_ON, "player_id": 101, "team_id": 10, "result_id": _FAIL, "time_seconds": 5.1},
        ]
    )
    games, report = extract_duels(a)
    assert len(games) == 0 and report.n_candidate == 0


def test_derived_outside_window_is_not_a_duel():
    a = _actions(
        [
            {"type_id": _TACKLE, "player_id": 100, "team_id": 10, "result_id": _SUCCESS, "time_seconds": 5.0},
            {"type_id": _TAKE_ON, "player_id": 200, "team_id": 20, "result_id": _FAIL, "time_seconds": 30.0},
        ]
    )
    games, report = extract_duels(a)
    assert len(games) == 0 and report.n_candidate == 0


def test_the_count_warning_of_the_duel_ratings_names_the_callers_line():
    """4.3: compute_duel_ratings reaches the count of extract_duels through another public function; the warning
    names the caller's own line."""
    acts = _actions(
        [
            {"type_id": _TACKLE, "player_id": 100, "team_id": 10, "result_id": _SUCCESS, "time_seconds": 5.0},
            {"type_id": _TAKE_ON, "player_id": 200, "team_id": 20, "result_id": _FAIL, "time_seconds": 5.1},
            {"type_id": _TACKLE, "player_id": 300, "team_id": 10, "result_id": _SUCCESS, "time_seconds": np.nan},
        ]
    )
    with pytest.warns(UserWarning, match="extract_duels: 1 row") as record:
        compute_duel_ratings(acts)
    assert {w.filename for w in record if "extract_duels: " in str(w.message)} == {__file__}
